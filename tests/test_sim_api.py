"""Tests for virtual combat simulator, ghost generator, match engine, CLI, and HTTP API."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from backpack_brawl_bot.api import create_server
from backpack_brawl_bot.cli import app
from backpack_brawl_bot.models import (
    Coord,
    GridState,
    ItemDef,
    PlacedItem,
    load_full_catalog,
    load_heroes,
)
from backpack_brawl_bot.sim import (
    StrategyConfig,
    VirtualMatchEngine,
    generate_ghost_board,
    optimize_strategy,
    replay_tracker_snapshot,
    simulate_combat,
    sweep_all_heroes,
)
from backpack_brawl_bot.state import PersistentBoardTracker


def _full_mask(rows: int = 5, cols: int = 5) -> list[list[bool]]:
    return [[True for _ in range(cols)] for _ in range(rows)]


@pytest.fixture(scope="module")
def shared_engine() -> VirtualMatchEngine:
    return VirtualMatchEngine(catalog=load_full_catalog(), heroes=load_heroes())


# ---------------------------------------------------------------------------
# Combat simulator tests
# ---------------------------------------------------------------------------


def test_combat_determinism_and_events(shared_engine: VirtualMatchEngine) -> None:
    catalog = shared_engine.catalog
    grid_a = GridState(
        rows=5,
        cols=5,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="p1", item_id="wooden_sword", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="p2", item_id="whetstone", origin=Coord(row=0, col=1)),
        ],
    )
    grid_b = GridState(
        rows=5,
        cols=5,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="o1", item_id="wooden_sword", origin=Coord(row=0, col=0)),
        ],
    )
    res1 = simulate_combat(grid_a, grid_b, catalog, seed=123, record_events=True)
    res2 = simulate_combat(grid_a, grid_b, catalog, seed=123, record_events=True)
    assert res1 == res2
    assert res1.duration_s > 0.0
    assert res1.duration_s <= 60.0
    assert len(res1.events) > 0
    assert res1.player_star_hits >= 1


def test_combat_stamina_starvation_and_fatigue(shared_engine: VirtualMatchEngine) -> None:
    catalog = shared_engine.catalog
    # Empty boards must terminate via fatigue ramp after 30s, never hang
    empty = GridState(rows=5, cols=5, unlocked_mask=_full_mask(), placed_items=[])
    fatigue_res = simulate_combat(empty, empty, catalog, seed=7)
    assert fatigue_res.duration_s > 30.0
    assert fatigue_res.duration_s <= 60.0
    assert fatigue_res.fatigue_damage_total > 0.0

    # Overloaded heavy weapons should trigger stamina starvation ticks
    heavy_weapons = [
        PlacedItem(instance_id=f"w{i}", item_id="wooden_sword", origin=Coord(row=0, col=i))
        for i in range(5)
    ]
    heavy_grid = GridState(rows=5, cols=5, unlocked_mask=_full_mask(), placed_items=heavy_weapons)
    starved_res = simulate_combat(heavy_grid, empty, catalog, seed=9)
    assert starved_res.player_stamina_starved_ticks > 0


# ---------------------------------------------------------------------------
# Ghost generator tests
# ---------------------------------------------------------------------------


def test_ghost_board_determinism_and_scaling(shared_engine: VirtualMatchEngine) -> None:
    catalog = shared_engine.catalog
    heroes = shared_engine.heroes

    g1 = generate_ghost_board(round_num=5, rank="heroic", catalog=catalog, seed=77, heroes=heroes)
    g2 = generate_ghost_board(round_num=5, rank="heroic", catalog=catalog, seed=77, heroes=heroes)
    assert g1 == g2
    assert g1.item_count > 0

    bronze_r1 = generate_ghost_board(round_num=1, rank="bronze", catalog=catalog, seed=10, heroes=heroes)
    legend_r15 = generate_ghost_board(round_num=15, rank="legendary", catalog=catalog, seed=10, heroes=heroes)
    assert legend_r15.unlocked_cells > bronze_r1.unlocked_cells
    assert legend_r15.max_hp > bronze_r1.max_hp
    assert legend_r15.starting_armor > bronze_r1.starting_armor

    with pytest.raises(ValueError, match="Unknown rank"):
        generate_ghost_board(round_num=1, rank="mythic_invalid", catalog=catalog, seed=1)


# ---------------------------------------------------------------------------
# VirtualMatchEngine tests
# ---------------------------------------------------------------------------


def test_match_determinism_termination_and_trace(shared_engine: VirtualMatchEngine) -> None:
    strat = StrategyConfig(name="cpsat_fast", use_cpsat=True, cpsat_time_limit_s=0.05)
    m1 = shared_engine.run_match(hero="enoch", rank="heroic", seed=42, strategy=strat, include_trace=True)
    m2 = shared_engine.run_match(hero="enoch", rank="heroic", seed=42, strategy=strat, include_trace=True)
    assert m1.won_match == m2.won_match
    assert m1.trophies == m2.trophies
    assert m1.rounds_played == m2.rounds_played
    assert m1.round_wins == m2.round_wins
    assert m1.crafts_completed == m2.crafts_completed
    assert len(m1.trace) == m1.rounds_played
    assert m1.trace[0].cpstat is not None
    assert m1.final_cpstat is not None
    # Proper termination condition
    assert m1.won_match or m1.lives_remaining == 0 or m1.rounds_played == strat.max_rounds


def test_batch_50_matches_speed_target(shared_engine: VirtualMatchEngine) -> None:
    strat = StrategyConfig(name="cpsat_bench", use_cpsat=True, cpsat_time_limit_s=0.025, cpsat_workers=1)
    t0 = time.perf_counter()
    report = shared_engine.run_batch(hero="enoch", n_matches=50, rank="heroic", base_seed=42, strategy=strat)
    elapsed = time.perf_counter() - t0
    assert report.n_matches == 50
    assert 0.0 <= report.match_win_rate <= 1.0
    assert elapsed <= 20.0, f"50 matches took {elapsed:.2f}s (target <= 20s)"


def test_compare_cpsat_vs_greedy(shared_engine: VirtualMatchEngine) -> None:
    strat_a = StrategyConfig(name="cpsat", use_cpsat=True, cpsat_time_limit_s=0.05, cpsat_workers=1)
    strat_b = StrategyConfig(name="greedy", use_cpsat=False)
    comp = shared_engine.compare_strategies(
        hero="ronan",
        strategy_a=strat_a,
        strategy_b=strat_b,
        n_matches=10,
        rank="bronze",
        base_seed=100,
    )
    assert comp.n_matches == 10
    assert comp.strategy_a.strategy_name == "cpsat"
    assert comp.strategy_b.strategy_name == "greedy"
    assert comp.trophy_delta == pytest.approx(
        comp.strategy_a.avg_trophies - comp.strategy_b.avg_trophies,
        abs=0.02,
    )


# ---------------------------------------------------------------------------
# CLI `bbb sim` tests
# ---------------------------------------------------------------------------


def test_cli_sim_and_json_out(tmp_path: Path) -> None:
    runner = CliRunner()
    out_file = tmp_path / "sim_report.json"
    result = runner.invoke(
        app,
        [
            "sim",
            "--hero",
            "ronan",
            "--rank",
            "bronze",
            "--matches",
            "5",
            "--seed",
            "11",
            "--json-out",
            str(out_file),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Sim (ronan @ bronze" in result.output
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["n_matches"] == 5
    assert data["hero"] == "ronan"

    cmp_result = runner.invoke(
        app,
        [
            "sim",
            "--hero",
            "enoch",
            "--rank",
            "heroic",
            "--matches",
            "4",
            "--seed",
            "42",
            "--compare-no-cpsat",
        ],
    )
    assert cmp_result.exit_code == 0, cmp_result.output
    assert "Compare (enoch @ heroic" in cmp_result.output
    assert "Delta (CP-SAT - Greedy):" in cmp_result.output


# ---------------------------------------------------------------------------
# Live HTTP API tests on ephemeral port 0
# ---------------------------------------------------------------------------


def _http_request(
    base_url: str,
    path: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_http_api_endpoints(shared_engine: VirtualMatchEngine) -> None:
    server = create_server(host="127.0.0.1", port=0, engine=shared_engine, quiet=True)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # GET /
        code, body = _http_request(base_url, "/")
        assert code == 200
        assert body["service"] == "backpack-brawl-bot"

        # GET /health
        code, body = _http_request(base_url, "/health")
        assert code == 200
        assert body["status"] == "ok"
        assert body["items"] >= 400
        assert body["heroes"] == 10

        # GET /heroes
        code, body = _http_request(base_url, "/heroes")
        assert code == 200
        assert body["count"] == 10

        # GET /catalog?hero=enoch&limit=5
        code, body = _http_request(base_url, "/catalog?hero=enoch&limit=5")
        assert code == 200
        assert body["count"] == 5
        assert len(body["items"]) == 5

        # POST /solve
        code, body = _http_request(
            base_url,
            "/solve",
            method="POST",
            payload={
                "hero": "enoch",
                "items": ["wooden_sword", "whetstone", "healing_herb"],
                "time_limit_s": 0.3,
            },
        )
        assert code == 200
        assert body["solution"]["status"] in ("OPTIMAL", "FEASIBLE")
        assert len(body["solution"]["placements"]) == 3
        assert body["cpstat"]["placed_count"] == 3

        # POST /simulate
        code, body = _http_request(
            base_url,
            "/simulate",
            method="POST",
            payload={"hero": "enoch", "rank": "heroic", "n_matches": 5, "base_seed": 42},
        )
        assert code == 200
        assert body["n_matches"] == 5
        assert body["hero"] == "enoch"

        # POST /compare
        code, body = _http_request(
            base_url,
            "/compare",
            method="POST",
            payload={"hero": "ronan", "rank": "bronze", "n_matches": 4, "base_seed": 42},
        )
        assert code == 200
        assert body["n_matches"] == 4
        assert "trophy_delta" in body

        # 404 unknown route
        code, body = _http_request(base_url, "/does-not-exist")
        assert code == 404

        # 400 unknown item_id
        code, body = _http_request(
            base_url,
            "/solve",
            method="POST",
            payload={"items": ["nonexistent_item_xyz"]},
        )
        assert code == 400

        # POST /replay (inline snapshot)
        tracker = PersistentBoardTracker.for_hero(
            "enoch",
            shared_engine.catalog,
            heroes=shared_engine.heroes,
        )
        tracker.round_num = 3
        code, body = _http_request(
            base_url,
            "/replay",
            method="POST",
            payload={"snapshot": tracker.to_dict(), "rank": "heroic", "n_matches": 5, "seed": 42},
        )
        assert code == 200
        assert body["hero"] == "enoch"
        assert body["round_num"] == 3
        assert body["diagnosis"] in ("ok", "layout", "stamina_starvation", "combat_power_economy")

        # POST /replay 400 missing snapshot
        code, body = _http_request(base_url, "/replay", method="POST", payload={"rank": "heroic"})
        assert code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_combat_status_effects_unit() -> None:
    """Verify poison, burn, thorns, and lifesteal mechanics directly."""
    from backpack_brawl_bot.models.catalog import Catalog

    poison_dagger = ItemDef(
        id="poison_dagger",
        name="Poison Dagger",
        cost=4,
        sell_value=2,
        rarity="uncommon",
        tags=("weapon", "poison"),
        cells=(Coord(row=0, col=0),),
        base_power=5.0,
        cooldown=1.0,
        stamina_cost=0.2,
        damage_min=4.0,
        damage_max=6.0,
        poison_apply=3.0,
        burn_apply=2.0,
        lifesteal_gain=1.0,
    )
    thorn_shield = ItemDef(
        id="thorn_shield",
        name="Thorn Shield",
        cost=4,
        sell_value=2,
        rarity="uncommon",
        tags=("armor", "shield"),
        cells=(Coord(row=0, col=0),),
        base_power=5.0,
        cooldown=1.5,
        armor_gain=8.0,
        thorns_gain=2.0,
    )
    cat = Catalog(items={"poison_dagger": poison_dagger, "thorn_shield": thorn_shield}, recipes={})
    g1 = GridState(
        rows=3,
        cols=3,
        unlocked_mask=_full_mask(3, 3),
        placed_items=[PlacedItem(instance_id="a", item_id="poison_dagger", origin=Coord(row=0, col=0))],
    )
    g2 = GridState(
        rows=3,
        cols=3,
        unlocked_mask=_full_mask(3, 3),
        placed_items=[PlacedItem(instance_id="b", item_id="thorn_shield", origin=Coord(row=0, col=0))],
    )
    res = simulate_combat(g1, g2, cat, seed=1)
    assert res.won is True
    assert res.player_damage_dealt > 0.0
    assert res.opponent_damage_dealt > 0.0  # Thorns damaged the attacker


# ---------------------------------------------------------------------------
# Telemetry, optimizer, hero sweep, and replay tests
# ---------------------------------------------------------------------------


def test_batch_and_compare_15_0_and_r1_r5_telemetry(shared_engine: VirtualMatchEngine) -> None:
    strat_a = StrategyConfig(name="cpsat", use_cpsat=True)
    strat_b = StrategyConfig(name="greedy", use_cpsat=False)
    comp = shared_engine.compare_strategies(
        hero="enoch",
        strategy_a=strat_a,
        strategy_b=strat_b,
        n_matches=8,
        rank="heroic",
        base_seed=42,
    )
    rep_a = comp.strategy_a
    assert 0.0 <= rep_a.perfect_run_rate <= 1.0
    assert 0.0 <= rep_a.r1_r5_win_rate <= 1.0
    assert sum(rep_a.trophy_distribution.values()) == 8
    assert comp.perfect_run_rate_delta == pytest.approx(
        rep_a.perfect_run_rate - comp.strategy_b.perfect_run_rate,
        abs=1e-4,
    )
    assert comp.r1_r5_win_rate_delta == pytest.approx(
        rep_a.r1_r5_win_rate - comp.strategy_b.r1_r5_win_rate,
        abs=1e-4,
    )


def test_optimizer_sweep_and_replay_snapshot(
    shared_engine: VirtualMatchEngine,
    tmp_path: Path,
) -> None:
    # 1. sweep_all_heroes across all 10 heroes
    sweep = sweep_all_heroes(rank="heroic", n_matches=2, base_seed=42, engine=shared_engine)
    assert len(sweep) == 10
    assert {r.hero for r in sweep} >= {"enoch", "ronan", "skara", "zahir"}

    # 2. optimize_strategy paired-seed hill-climb
    opt = optimize_strategy(
        hero="enoch",
        rank="heroic",
        n_matches=4,
        base_seed=42,
        max_evals=3,
        engine=shared_engine,
    )
    assert opt.evaluations == 3
    assert len(opt.history) == 3
    assert opt.before_after.n_matches == 4

    # 3. replay_tracker_snapshot from saved JSON
    tracker = PersistentBoardTracker.for_hero(
        "enoch",
        shared_engine.catalog,
        heroes=shared_engine.heroes,
    )
    tracker.round_num = 4
    snap_path = tracker.save_json(tmp_path / "enoch_r4_state.json")
    rep = replay_tracker_snapshot(
        snap_path,
        rank="heroic",
        n_matches=6,
        seed=42,
        engine=shared_engine,
    )
    assert rep.hero == "enoch"
    assert rep.round_num == 4
    assert rep.diagnosis in ("ok", "layout", "stamina_starvation", "combat_power_economy")
    assert rep.diagnosis_reasons

    # 4. CLI smoke checks for optimize, sweep-heroes, replay
    runner = CliRunner()
    res_opt = runner.invoke(
        app,
        ["optimize", "--hero", "enoch", "--rank", "heroic", "--matches", "2", "--max-evals", "2"],
    )
    assert res_opt.exit_code == 0, res_opt.output
    assert "Optimize (enoch @ heroic" in res_opt.output

    res_sweep = runner.invoke(
        app,
        ["sweep-heroes", "--rank", "heroic", "--matches", "1", "--seed", "42"],
    )
    assert res_sweep.exit_code == 0, res_sweep.output
    assert "Hero Sweep (@ heroic" in res_sweep.output

    res_rep = runner.invoke(
        app,
        ["replay", str(snap_path), "--rank", "heroic", "--matches", "4", "--seed", "42"],
    )
    assert res_rep.exit_code == 0, res_rep.output
    assert "Replay (enoch @ heroic R4" in res_rep.output
