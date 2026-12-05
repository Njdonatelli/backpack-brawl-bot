"""Unit tests for Candidate 5: Marginal Board-EV evaluator and ghost calibration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.catalog_builder import load_full_catalog
from backpack_brawl_bot.solver.board_ev import (
    BoardEval,
    BoardEvaluator,
    EvWeights,
    MarginalMoveEval,
    best_swap_for_offer,
    delta_ev,
    evaluate_board,
)
from backpack_brawl_bot.solver.ev_calibration import (
    EvCalibrationReport,
    calibrate_ev_weights_from_ghosts,
)


@pytest.fixture(scope="module")
def full_catalog() -> Catalog:
    return load_full_catalog()


def test_evaluate_board_empty_and_additive_decomposition(full_catalog: Catalog) -> None:
    empty = evaluate_board([], full_catalog, hero="enoch")
    assert empty == BoardEval(
        total_ev=0.0,
        base_power_ev=0.0,
        star_potential_ev=0.0,
        hero_bag_ev=0.0,
        mechanic_synergy_ev=0.0,
        stamina_penalty=0.0,
        per_item_ev={},
    )

    board = ["grim_scythe", "harvest_pumpkin", "jack_o_lantern", "rock"]
    res = evaluate_board(board, full_catalog, hero="enoch", round_num=6, unlocked_cells=24)

    expected_total = round(
        res.base_power_ev
        + res.star_potential_ev
        + res.hero_bag_ev
        + res.mechanic_synergy_ev
        - res.stamina_penalty,
        4,
    )
    assert res.total_ev == pytest.approx(expected_total, abs=1e-4)
    # Distinct board items decompose total_ev exactly into per_item_ev.
    assert set(res.per_item_ev.keys()) == set(board)
    assert sum(res.per_item_ev.values()) == pytest.approx(res.total_ev, abs=1e-3)
    assert res.per_item_ev["grim_scythe"] > res.per_item_ev["rock"]
    assert res.per_item_ev["jack_o_lantern"] > res.per_item_ev["rock"]
    assert res.star_potential_ev > 0.0
    assert res.hero_bag_ev > 0.0
    assert res.mechanic_synergy_ev > 0.0


def test_evaluate_board_hero_bag_capacity_and_hero_perks(full_catalog: Catalog) -> None:
    # Ronan Hero Bag specifically rewards Cactus (+6.0) and Shields (+3.0).
    ronan_board = ["cactus", "spiked_shield"]
    ev_ronan = evaluate_board(ronan_board, full_catalog, hero="ronan", unlocked_cells=24)
    ev_enoch = evaluate_board(ronan_board, full_catalog, hero="enoch", unlocked_cells=24)
    assert ev_ronan.hero_bag_ev > ev_enoch.hero_bag_ev

    # Hero Bag is 2x3 (6 cells): a better straddling item displaces a 1-cell item (`rock`),
    # and once 6 strong slots are filled, a 7th lower-priority item adds 0.0 Hero Bag EV.
    six_strong = [
        "cactus",
        "spiked_shield",
        "thornwall",
        "wooden_sword",
        "sash",
        "nightshade",
    ]
    seven_items = [*six_strong, "rock"]
    ev_six = evaluate_board(six_strong, full_catalog, hero="ronan", unlocked_cells=30)
    ev_seven = evaluate_board(seven_items, full_catalog, hero="ronan", unlocked_cells=30)
    assert ev_seven.hero_bag_ev == pytest.approx(ev_six.hero_bag_ev, abs=1e-4)


def test_evaluate_board_stamina_overdraft_and_relief(full_catalog: Catalog) -> None:
    # Three heavy stamina-consuming weapons exceed baseline stamina regen.
    heavy_board = ["soulharvester", "grim_scythe", "simple_sickle", "wooden_sword"]
    ev_starved = evaluate_board(
        heavy_board,
        full_catalog,
        hero="enoch",
        round_num=8,
        unlocked_cells=32,
        hero_stamina_regen=1.15,
    )
    assert ev_starved.stamina_penalty > 0.0

    # Adding a stamina-supply item (heavenly_skull / stamina_potion) relieves overdraft penalty.
    move_relief = delta_ev(
        heavy_board,
        "stamina_potion",
        full_catalog,
        hero="enoch",
        gold_cost=4,
        round_num=8,
        unlocked_cells=32,
        hero_stamina_regen=1.15,
    )
    ev_relieved = evaluate_board(
        [*heavy_board, "stamina_potion"],
        full_catalog,
        hero="enoch",
        round_num=8,
        unlocked_cells=32,
        hero_stamina_regen=1.15,
    )
    assert ev_relieved.stamina_penalty < ev_starved.stamina_penalty
    assert any("stamina_relief" in r for r in move_relief.reasons)


def test_delta_ev_synergistic_beats_filler_and_normalizes_gold_and_cells(
    full_catalog: Catalog,
) -> None:
    board = ["grim_scythe", "harvest_pumpkin", "jack_o_lantern"]

    syn_move = delta_ev(
        board,
        "cat_o_lantern",
        full_catalog,
        hero="enoch",
        gold_cost=8,
        round_num=6,
        unlocked_cells=24,
    )
    filler_move = delta_ev(
        board,
        "sash",
        full_catalog,
        hero="enoch",
        gold_cost=3,
        round_num=6,
        unlocked_cells=24,
    )
    assert isinstance(syn_move, MarginalMoveEval)
    assert syn_move.delta_ev > filler_move.delta_ev
    assert syn_move.ev_per_gold > filler_move.ev_per_gold
    assert syn_move.ev_per_cell > filler_move.ev_per_cell

    # High-cost low-EV item loses sharply on ev_per_gold.
    expensive_filler = delta_ev(
        board,
        "sash",
        full_catalog,
        hero="enoch",
        gold_cost=12,
        round_num=6,
        unlocked_cells=24,
    )
    assert expensive_filler.ev_per_gold < filler_move.ev_per_gold
    assert expensive_filler.ev_per_gold == pytest.approx(
        expensive_filler.delta_ev / 12.0, abs=1e-4
    )

    # Oversized low-EV item (e.g., 4-cell wooden_buckler vs 2-cell cat_o_lantern on Enoch)
    # loses cleanly on ev_per_cell.
    oversized_low = delta_ev(
        board,
        "wooden_buckler",
        full_catalog,
        hero="enoch",
        gold_cost=4,
        round_num=6,
        unlocked_cells=24,
    )
    buckler_cells = len(full_catalog.items["wooden_buckler"].cells)
    assert buckler_cells >= 4
    assert oversized_low.ev_per_cell == pytest.approx(
        oversized_low.delta_ev / buckler_cells, abs=1e-4
    )
    assert oversized_low.ev_per_cell < syn_move.ev_per_cell

    # Exact identity: delta_ev == EV(board + add) - EV(board).
    ev_before = evaluate_board(board, full_catalog, hero="enoch", round_num=6, unlocked_cells=24)
    ev_after = evaluate_board(
        [*board, "cat_o_lantern"], full_catalog, hero="enoch", round_num=6, unlocked_cells=24
    )
    assert syn_move.delta_ev == pytest.approx(ev_after.total_ev - ev_before.total_ev, abs=1e-4)

    # Dropping a missing item raises ValueError.
    with pytest.raises(ValueError, match="not present on board"):
        delta_ev(board, "cat_o_lantern", full_catalog, drop_item_id="nonexistent_item")


def test_best_swap_for_offer_evicts_weak_filler_and_respects_protected_ids(
    full_catalog: Catalog,
) -> None:
    board = ["grim_scythe", "harvest_pumpkin", "jack_o_lantern", "rock"]

    # Unprotected: must evict weak filler `rock`.
    swap = best_swap_for_offer(
        board,
        "cat_o_lantern",
        full_catalog,
        hero="enoch",
        gold_cost=8,
        round_num=6,
        unlocked_cells=24,
    )
    assert swap is not None
    assert swap.drop_item_id == "rock"
    assert swap.add_item_id == "cat_o_lantern"
    assert swap.delta_ev > 0.0

    # Protected `rock`: must NEVER evict `rock`, choosing next weakest eligible item instead.
    swap_prot = best_swap_for_offer(
        board,
        "cat_o_lantern",
        full_catalog,
        hero="enoch",
        gold_cost=8,
        round_num=6,
        unlocked_cells=24,
        protected_ids=frozenset({"rock"}),
    )
    assert swap_prot is not None
    assert swap_prot.drop_item_id != "rock"
    assert swap_prot.delta_ev > 0.0

    # All items protected -> must return None.
    assert (
        best_swap_for_offer(
            board,
            "cat_o_lantern",
            full_catalog,
            hero="enoch",
            gold_cost=8,
            protected_ids=frozenset(board),
        )
        is None
    )

    # Weak offer against strong board -> no net-positive swap exists -> returns None.
    strong_board = ["soulharvester", "cat_o_lantern", "jack_o_lantern", "ancient_soul"]
    assert (
        best_swap_for_offer(
            strong_board,
            "rock",
            full_catalog,
            hero="enoch",
            gold_cost=1,
            round_num=10,
            unlocked_cells=24,
        )
        is None
    )


def test_board_evaluator_wrapper_ranks_offers(full_catalog: Catalog) -> None:
    evaluator = BoardEvaluator(full_catalog, hero="enoch", weights=EvWeights())
    board = ["grim_scythe", "harvest_pumpkin", "jack_o_lantern"]
    ranked = evaluator.rank_offers(
        board,
        [("sash", 3), ("cat_o_lantern", 8), ("rock", 1)],
        round_num=6,
        unlocked_cells=24,
    )
    assert ranked[0].add_item_id == "cat_o_lantern"


def test_crowded_board_swap_beats_overstuffing_and_duplicates_handled(
    full_catalog: Catalog,
) -> None:
    # 13 cells occupied on a tight 13-cell board: overstuffing penalizes fit_scale,
    # while swapping out weak filler (`sash`, 2 cells) for `cat_o_lantern` (2 cells)
    # stays at full 100% fit_scale and outperforms raw addition.
    tight_board = ["grim_scythe", "jack_o_lantern", "harvest_pumpkin", "wooden_sword", "sash"]
    # Cells: 4 + 2 + 2 + 2 + 2 = 12 cells.
    add_only = delta_ev(
        tight_board,
        "cat_o_lantern",
        full_catalog,
        hero="enoch",
        gold_cost=8,
        round_num=5,
        unlocked_cells=12,
    )
    swap_sash = delta_ev(
        tight_board,
        "cat_o_lantern",
        full_catalog,
        drop_item_id="sash",
        hero="enoch",
        gold_cost=8,
        round_num=5,
        unlocked_cells=12,
    )
    assert swap_sash.delta_ev > add_only.delta_ev

    # Duplicate items on board preserve exact additive decomposition into total_ev.
    dup_eval = evaluate_board(
        ["cactus", "cactus", "spiked_shield"],
        full_catalog,
        hero="ronan",
        unlocked_cells=20,
    )
    assert dup_eval.per_item_ev["cactus"] > 0.0
    assert sum(dup_eval.per_item_ev.values()) == pytest.approx(dup_eval.total_ev, abs=1e-3)
    assert dup_eval.total_ev == pytest.approx(
        dup_eval.base_power_ev
        + dup_eval.star_potential_ev
        + dup_eval.hero_bag_ev
        + dup_eval.mechanic_synergy_ev
        - dup_eval.stamina_penalty,
        abs=1e-4,
    )

    # Placed bags in `board_item_ids` must NOT double-count `unlocked_cells` past capacity.
    crowded_items = ["wooden_sword"] * 12  # 24 cells > 16 unlocked
    ev_no_bags = evaluate_board(crowded_items, full_catalog, hero="enoch", unlocked_cells=16)
    ev_with_bags = evaluate_board(
        ["bag_of_lost_souls", "armor_pack", *crowded_items],
        full_catalog,
        hero="enoch",
        unlocked_cells=16,
    )
    # Bags add only their own base_power (0.5 * cells); sword fit_scale stays penalized identically!
    assert ev_with_bags.per_item_ev["wooden_sword"] == pytest.approx(
        ev_no_bags.per_item_ev["wooden_sword"], abs=1e-3
    )


def test_calibrate_ev_weights_from_real_mined_ghosts_readonly(full_catalog: Catalog) -> None:
    ghosts_path = Path(__file__).resolve().parents[1] / "data" / "mined_ghosts.json"
    assert ghosts_path.is_file()
    digest_before = hashlib.sha256(ghosts_path.read_bytes()).hexdigest()

    report_enoch = calibrate_ev_weights_from_ghosts(
        full_catalog, ghosts_path=ghosts_path, hero="enoch"
    )
    report_ronan = calibrate_ev_weights_from_ghosts(
        full_catalog, ghosts_path=ghosts_path, hero="ronan"
    )

    # Pure read-only guarantee: data/mined_ghosts.json is untouched.
    digest_after = hashlib.sha256(ghosts_path.read_bytes()).hexdigest()
    assert digest_after == digest_before

    for report in (report_enoch, report_ronan):
        assert isinstance(report, EvCalibrationReport)
        assert report.mined_runs_count > 0
        assert report.late_sample_count >= 4
        assert report.early_sample_count >= 4
        assert report.late_mean_ev > report.early_mean_ev
        assert report.ev_separation > 0.0
        assert 0.75 <= report.recommended_weights.star_weight <= 1.50
        assert 0.75 <= report.recommended_weights.mechanic_weight <= 1.50
        assert 0.85 <= report.recommended_weights.hero_bag_weight <= 1.25
        assert len(report.mechanic_weights) > 0

    # Enoch calibration surfaces Enoch core mechanics; Ronan surfaces Ronan core mechanics.
    top_enoch = set(list(report_enoch.mechanic_weights.keys())[:5])
    top_ronan = set(list(report_ronan.mechanic_weights.keys())[:5])
    assert top_enoch & {"soul_trapper", "curse", "blind", "max_health", "lifesteal"}
    assert top_ronan & {"thorns", "armor", "empower", "bleed", "luck"}


def test_calibrate_ev_weights_explicit_ghost_records_fixture(
    full_catalog: Catalog, tmp_path: Path
) -> None:
    fixture_path = tmp_path / "custom_ghosts.json"
    payload = {
        "summary": {"completed_runs_mined": 10},
        "calibrated_profiles": {"heroic": {"synergy_bias": 0.80, "fill_ratio": 0.80}},
        "ghosts": [
            {
                "hero": "enoch",
                "round_num": 12,
                "rank": "heroic",
                "unlocked_cells": 36,
                "item_ids": [
                    "soulharvester",
                    "cat_o_lantern",
                    "jack_o_lantern",
                    "ancient_soul",
                    "black_cat",
                ],
            },
            {
                "hero": "enoch",
                "round_num": 13,
                "rank": "legendary",
                "unlocked_cells": 38,
                "item_ids": [
                    "grim_scythe",
                    "harvest_pumpkin",
                    "jack_o_lantern",
                    "cat_o_lantern",
                    "ancient_soul",
                ],
            },
            {
                "hero": "enoch",
                "round_num": 2,
                "rank": "bronze",
                "unlocked_cells": 16,
                "item_ids": ["rock", "sash", "wooden_sword"],
            },
            {
                "hero": "enoch",
                "round_num": 3,
                "rank": "bronze",
                "unlocked_cells": 18,
                "item_ids": ["rock", "nightshade", "wooden_sword"],
            },
        ],
    }
    fixture_path.write_text(json.dumps(payload), encoding="utf-8")

    report = calibrate_ev_weights_from_ghosts(
        full_catalog, ghosts_path=fixture_path, hero="enoch"
    )
    assert report.late_sample_count == 2
    assert report.early_sample_count == 2
    assert report.late_mean_ev > report.early_mean_ev
    assert report.late_star_mean > report.early_star_mean
    assert report.late_mechanic_mean > report.early_mechanic_mean
    assert any("loaded_explicit_ghost_cohorts" in n for n in report.notes)


def test_calibrate_ev_weights_from_real_runs_jsonl_cohorts(
    full_catalog: Catalog, tmp_path: Path
) -> None:
    run_file = tmp_path / "run_20261204_120000_000001.jsonl"
    records = [
        {"event": "live_start", "hero": "enoch"},
        {"screen": "SHOP", "round_num": 1, "unlocked_cells": 16, "bought_names": ["Rock", "Sash"]},
        {"event": "battle_log_assessment", "round_num": 1, "outcome": "LOSS"},
        {"screen": "SHOP", "round_num": 2, "unlocked_cells": 18, "bought_names": ["Wooden Sword"]},
        {"event": "battle_log_assessment", "round_num": 2, "outcome": "LOSS"},
        {"event": "match_summary", "won_match": False},
        {"event": "live_start", "hero": "enoch"},
        {
            "screen": "SHOP",
            "round_num": 8,
            "unlocked_cells": 32,
            "board_items": ["soulharvester", "cat_o_lantern", "jack_o_lantern", "ancient_soul"],
        },
        {"event": "battle_log_assessment", "round_num": 8, "outcome": "WIN"},
        {
            "screen": "SHOP",
            "round_num": 9,
            "unlocked_cells": 34,
            "board_items": ["grim_scythe", "cat_o_lantern", "jack_o_lantern", "black_cat"],
        },
        {"event": "battle_log_assessment", "round_num": 9, "outcome": "WIN"},
    ]
    run_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    report = calibrate_ev_weights_from_ghosts(
        full_catalog,
        ghosts_path=tmp_path / "missing.json",
        hero="enoch",
        runs_dir=tmp_path,
    )
    assert report.late_sample_count == 2
    assert report.early_sample_count == 2
    assert report.late_mean_ev > report.early_mean_ev
    assert any("empirical_runs_jsonl" in n for n in report.notes)
