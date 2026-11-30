"""Hero sweep, paired-seed strategy optimizer, and board-snapshot replay analyzer."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from backpack_brawl_bot.models import CPStatReport, GridState, PlacementSolution
from backpack_brawl_bot.sim.combat import simulate_combat
from backpack_brawl_bot.sim.engine import (
    BatchReport,
    CompareReport,
    StrategyConfig,
    VirtualMatchEngine,
)
from backpack_brawl_bot.sim.ghosts import generate_ghost_board
from backpack_brawl_bot.solver import PlacementSolver, compute_board_stats
from backpack_brawl_bot.state import PersistentBoardTracker


class OptimizationStep(BaseModel):
    """Single evaluation recorded during hill-climb optimization."""

    eval_index: int
    param_changed: str
    strategy_name: str
    perfect_run_rate: float
    match_win_rate: float
    r1_r5_win_rate: float
    avg_trophies: float
    avg_star_hits: float
    avg_crafts: float
    improved: bool


class OptimizationResult(BaseModel):
    """Result of deterministic paired-seed hill-climb over `StrategyConfig`."""

    hero: str
    rank: str
    n_matches: int
    base_seed: int
    evaluations: int
    baseline_config: StrategyConfig
    best_config: StrategyConfig
    before_after: CompareReport
    history: list[OptimizationStep] = Field(default_factory=list)
    elapsed_s: float


class ReplayReport(BaseModel):
    """Diagnostic replay of a saved `PersistentBoardTracker` snapshot against rank ghosts."""

    snapshot_path: str | None = None
    hero: str
    rank: str
    round_num: int
    unlocked_cells: int
    placed_count: int
    n_matches: int
    seed: int
    original_win_rate: float
    optimized_win_rate: float
    win_rate_delta: float
    original_avg_star_hits: float
    optimized_avg_star_hits: float
    star_hits_delta: float
    original_avg_starved_ticks: float
    optimized_avg_starved_ticks: float
    dps_delta: float
    diagnosis: Literal["ok", "layout", "stamina_starvation", "combat_power_economy"]
    diagnosis_reasons: list[str] = Field(default_factory=list)
    original_cpstat: CPStatReport
    optimized_cpstat: CPStatReport
    cpsat_solution: PlacementSolution
    elapsed_s: float


def _objective_tuple(report: BatchReport) -> tuple[float, float, float, float]:
    """Lexicographic objective maximizing (perfect_run_rate, match_win_rate, r1_r5_win_rate, avg_trophies)."""
    return (
        report.perfect_run_rate,
        report.match_win_rate,
        report.r1_r5_win_rate,
        report.avg_trophies,
    )


def _compare_from_reports(
    rep_a: BatchReport,
    rep_b: BatchReport,
    elapsed_s: float,
) -> CompareReport:
    """Build a `CompareReport` from two precomputed `BatchReport`s on identical seeds."""
    return CompareReport(
        hero=rep_a.hero,
        rank=rep_a.rank,
        n_matches=rep_a.n_matches,
        base_seed=rep_a.base_seed,
        strategy_a=rep_a,
        strategy_b=rep_b,
        trophy_delta=round(rep_a.avg_trophies - rep_b.avg_trophies, 2),
        match_win_rate_delta=round(rep_a.match_win_rate - rep_b.match_win_rate, 4),
        perfect_run_rate_delta=round(rep_a.perfect_run_rate - rep_b.perfect_run_rate, 4),
        r1_r5_win_rate_delta=round(rep_a.r1_r5_win_rate - rep_b.r1_r5_win_rate, 4),
        round_win_rate_delta=round(rep_a.avg_round_win_rate - rep_b.avg_round_win_rate, 4),
        star_hits_delta=round(rep_a.avg_star_hits - rep_b.avg_star_hits, 2),
        crafts_delta=round(rep_a.avg_crafts - rep_b.avg_crafts, 2),
        elapsed_s=round(elapsed_s, 3),
    )


def sweep_all_heroes(
    rank: str = "heroic",
    n_matches: int = 30,
    base_seed: int = 42,
    strategy: StrategyConfig | None = None,
    *,
    engine: VirtualMatchEngine | None = None,
) -> list[BatchReport]:
    """Simulate all 10 unlocked heroes using their real stats/levels from `unlocked_heroes.json`."""
    eng = engine if engine is not None else VirtualMatchEngine()
    strat = strategy if strategy is not None else StrategyConfig(name="cpsat_sweep", use_cpsat=True)
    reports: list[BatchReport] = []
    # Sort by hero level descending (then name) so highest-level heroes appear first.
    hero_items = sorted(
        eng.heroes.items(),
        key=lambda kv: (-int(getattr(kv[1], "level", 1)), kv[0]),
    )
    for hero_key, _ in hero_items:
        reports.append(
            eng.run_batch(
                hero=hero_key,
                n_matches=n_matches,
                rank=rank,
                base_seed=base_seed,
                strategy=strat,
            )
        )
    return reports


def optimize_strategy(
    hero: str = "enoch",
    rank: str = "heroic",
    n_matches: int = 80,
    base_seed: int = 42,
    max_evals: int = 12,
    *,
    baseline: StrategyConfig | None = None,
    engine: VirtualMatchEngine | None = None,
) -> OptimizationResult:
    """Deterministic paired-seed hill-climb over `StrategyConfig`."""
    t0 = time.perf_counter()
    eng = engine if engine is not None else VirtualMatchEngine()
    eval_budget = max(1, max_evals)

    base_cfg = (
        baseline.model_copy(update={"name": f"{hero.lower()}_baseline"})
        if baseline is not None
        else StrategyConfig(name=f"{hero.lower()}_baseline", use_cpsat=True)
    )
    baseline_report = eng.run_batch(
        hero=hero,
        n_matches=n_matches,
        rank=rank,
        base_seed=base_seed,
        strategy=base_cfg,
    )

    best_cfg = base_cfg
    best_report = baseline_report
    best_obj = _objective_tuple(baseline_report)

    history: list[OptimizationStep] = [
        OptimizationStep(
            eval_index=1,
            param_changed="baseline",
            strategy_name=base_cfg.name,
            perfect_run_rate=baseline_report.perfect_run_rate,
            match_win_rate=baseline_report.match_win_rate,
            r1_r5_win_rate=baseline_report.r1_r5_win_rate,
            avg_trophies=baseline_report.avg_trophies,
            avg_star_hits=baseline_report.avg_star_hits,
            avg_crafts=baseline_report.avg_crafts,
            improved=False,
        )
    ]

    # Curated coordinate-search grid ordered by highest expected leverage on 15-0 & early rounds.
    search_space: list[tuple[str, list[Any]]] = [
        ("max_rerolls_per_round", [2, 0, 3]),
        ("target_bag_cells", [40, 28, 46]),
        ("bag_priority_until_round", [12, 7, 14]),
        ("max_stamina_ratio", [1.05, 1.35, 1.50]),
        ("stamina_overdraft_penalty", [14.0, 4.0, 20.0]),
        ("enable_sell_weak", [False]),
        ("cpsat_every_n_rounds", [1]),
    ]

    evals_done = 1
    seen_configs: set[str] = {base_cfg.model_dump_json(exclude={"name"})}

    for param, candidates in search_space:
        if evals_done >= eval_budget:
            break
        for val in candidates:
            if evals_done >= eval_budget:
                break
            if getattr(best_cfg, param) == val:
                continue
            cand_cfg = best_cfg.model_copy(
                update={
                    param: val,
                    "name": f"{hero.lower()}_opt_{evals_done + 1}",
                }
            )
            sig = cand_cfg.model_dump_json(exclude={"name"})
            if sig in seen_configs:
                continue
            seen_configs.add(sig)

            evals_done += 1
            cand_report = eng.run_batch(
                hero=hero,
                n_matches=n_matches,
                rank=rank,
                base_seed=base_seed,
                strategy=cand_cfg,
            )
            cand_obj = _objective_tuple(cand_report)
            improved = cand_obj > best_obj
            if improved:
                best_cfg = cand_cfg
                best_report = cand_report
                best_obj = cand_obj

            history.append(
                OptimizationStep(
                    eval_index=evals_done,
                    param_changed=f"{param}={val}",
                    strategy_name=cand_cfg.name,
                    perfect_run_rate=cand_report.perfect_run_rate,
                    match_win_rate=cand_report.match_win_rate,
                    r1_r5_win_rate=cand_report.r1_r5_win_rate,
                    avg_trophies=cand_report.avg_trophies,
                    avg_star_hits=cand_report.avg_star_hits,
                    avg_crafts=cand_report.avg_crafts,
                    improved=improved,
                )
            )

    best_cfg = best_cfg.model_copy(update={"name": f"{hero.lower()}_optimized"})
    best_report = best_report.model_copy(update={"strategy_name": best_cfg.name})
    elapsed = round(time.perf_counter() - t0, 3)

    return OptimizationResult(
        hero=best_report.hero,
        rank=best_report.rank,
        n_matches=n_matches,
        base_seed=base_seed,
        evaluations=evals_done,
        baseline_config=base_cfg,
        best_config=best_cfg,
        before_after=_compare_from_reports(best_report, baseline_report, elapsed),
        history=history,
        elapsed_s=elapsed,
    )


def replay_tracker_snapshot(
    snapshot_path: Path | str | dict[str, Any] | PersistentBoardTracker,
    rank: str = "heroic",
    n_matches: int = 20,
    seed: int = 42,
    *,
    engine: VirtualMatchEngine | None = None,
    time_limit_s: float = 0.5,
) -> ReplayReport:
    """Replay a saved `PersistentBoardTracker` JSON against rank ghosts and diagnose failures."""
    t0 = time.perf_counter()
    eng = engine if engine is not None else VirtualMatchEngine()

    path_str: str | None = None
    if isinstance(snapshot_path, PersistentBoardTracker):
        tracker = snapshot_path
    elif isinstance(snapshot_path, dict):
        tracker = PersistentBoardTracker.from_dict(snapshot_path)
    else:
        path_obj = Path(snapshot_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"Tracker snapshot not found: {path_obj}")
        path_str = str(path_obj)
        tracker = PersistentBoardTracker.load_json(path_obj)

    hero_key, hero_def = eng._resolve_hero(tracker.hero)
    round_num = max(1, tracker.round_num)
    orig_grid = tracker.to_grid_state()
    orig_cpstat = compute_board_stats(orig_grid, eng.catalog, hero=hero_def)

    solver = PlacementSolver(time_limit_s=time_limit_s, num_search_workers=1)
    stamina_regen = float(hero_def.stamina_regen) * 1.20 if hero_def is not None else 1.32
    solution = solver.solve(
        orig_grid,
        eng.catalog,
        stamina_regen=stamina_regen,
        stamina_overdraft_penalty=10.0,
        prior_placements=orig_grid.placed_items,
    )

    opt_grid = GridState(
        rows=orig_grid.rows,
        cols=orig_grid.cols,
        unlocked_mask=orig_grid.unlocked_mask,
        bag_bonuses=orig_grid.bag_bonuses,
        placed_items=solution.placements if solution.placements else orig_grid.placed_items,
        storage_items=[],
    )
    opt_cpstat = compute_board_stats(opt_grid, eng.catalog, hero=hero_def, solution=solution)

    count = max(1, n_matches)
    orig_wins = 0
    opt_wins = 0
    orig_stars_total = 0
    opt_stars_total = 0
    orig_starved_total = 0
    opt_starved_total = 0

    for idx in range(count):
        ghost_seed = ((seed + idx) * 1009 + round_num * 97 + 13) & 0x7FFFFFFF
        combat_seed = ((seed + idx) * 2027 + round_num * 131 + 29) & 0x7FFFFFFF
        ghost = generate_ghost_board(
            round_num=round_num,
            rank=rank,
            catalog=eng.catalog,
            seed=ghost_seed,
            heroes=eng.heroes,
        )
        opp_hero = eng.heroes.get(ghost.hero_name.lower())

        res_orig = simulate_combat(
            orig_grid,
            ghost.grid,
            eng.catalog,
            player_hero=hero_def,
            opponent_hero=opp_hero,
            round_num=round_num,
            seed=combat_seed,
            opponent_hp_override=ghost.max_hp,
            opponent_armor_override=ghost.starting_armor,
        )
        res_opt = simulate_combat(
            opt_grid,
            ghost.grid,
            eng.catalog,
            player_hero=hero_def,
            opponent_hero=opp_hero,
            round_num=round_num,
            seed=combat_seed,
            opponent_hp_override=ghost.max_hp,
            opponent_armor_override=ghost.starting_armor,
        )
        if res_orig.won:
            orig_wins += 1
        if res_opt.won:
            opt_wins += 1
        orig_stars_total += res_orig.player_star_hits
        opt_stars_total += res_opt.player_star_hits
        orig_starved_total += res_orig.player_stamina_starved_ticks
        opt_starved_total += res_opt.player_stamina_starved_ticks

    orig_wr = round(orig_wins / count, 4)
    opt_wr = round(opt_wins / count, 4)
    wr_delta = round(opt_wr - orig_wr, 4)
    orig_stars = round(orig_stars_total / count, 2)
    opt_stars = round(opt_stars_total / count, 2)
    orig_starved = round(orig_starved_total / count, 2)
    opt_starved = round(opt_starved_total / count, 2)
    dps_delta = round(opt_cpstat.estimated_dps - orig_cpstat.estimated_dps, 2)

    reasons: list[str] = []
    if orig_wr >= 0.60:
        diagnosis: Literal["ok", "layout", "stamina_starvation", "combat_power_economy"] = "ok"
        reasons.append(f"Original board already beats {orig_wr * 100:.1f}% of {rank} R{round_num} ghosts.")
    elif wr_delta >= 0.10 or (opt_wr >= 0.50 and orig_wr < 0.50):
        diagnosis = "layout"
        reasons.append(
            f"CP-SAT re-layout lifts win rate by {wr_delta * 100:+.1f}pp "
            f"({orig_wr * 100:.1f}% -> {opt_wr * 100:.1f}%), "
            f"stars {orig_stars:.1f} -> {opt_stars:.1f}."
        )
    elif orig_cpstat.stamina_starved or orig_starved >= 3.0:
        diagnosis = "stamina_starvation"
        reasons.append(
            f"Stamina demand {orig_cpstat.stamina_demand_per_sec:.2f}/s exceeds regen "
            f"{orig_cpstat.stamina_regen_per_sec:.2f}/s (avg {orig_starved:.1f} starved ticks)."
        )
    else:
        diagnosis = "combat_power_economy"
        reasons.append(
            f"Even after CP-SAT re-layout ({opt_wr * 100:.1f}% WR, {opt_cpstat.estimated_dps:.1f} DPS, "
            f"{orig_cpstat.unlocked_cells} unlocked cells), board power trails {rank} R{round_num} ghosts."
        )

    if opt_stars > orig_stars:
        reasons.append(f"CP-SAT adds +{opt_stars - orig_stars:.2f} avg star hits per combat.")
    if orig_cpstat.unlocked_cells < min(30, 14 + round_num * 2):
        reasons.append(
            f"Bag space ({orig_cpstat.unlocked_cells} cells) is below R{round_num} target."
        )

    return ReplayReport(
        snapshot_path=path_str,
        hero=hero_key,
        rank=rank.strip().lower(),
        round_num=round_num,
        unlocked_cells=orig_cpstat.unlocked_cells,
        placed_count=orig_cpstat.placed_count,
        n_matches=count,
        seed=seed,
        original_win_rate=orig_wr,
        optimized_win_rate=opt_wr,
        win_rate_delta=wr_delta,
        original_avg_star_hits=orig_stars,
        optimized_avg_star_hits=opt_stars,
        star_hits_delta=round(opt_stars - orig_stars, 2),
        original_avg_starved_ticks=orig_starved,
        optimized_avg_starved_ticks=opt_starved,
        dps_delta=dps_delta,
        diagnosis=diagnosis,
        diagnosis_reasons=reasons,
        original_cpstat=orig_cpstat,
        optimized_cpstat=opt_cpstat,
        cpsat_solution=solution,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
