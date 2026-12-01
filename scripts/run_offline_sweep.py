"""Multi-core offline strategy sweep over VirtualMatchEngine for Ronan and Enoch."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backpack_brawl_bot.models import load_full_catalog, load_heroes
from backpack_brawl_bot.sim.engine import BatchReport, StrategyConfig, VirtualMatchEngine

DEFAULT_HEROES = ("ronan", "enoch")
DEFAULT_RANKS = ("silver", "gold", "diamond", "heroic")
DEFAULT_OUTPUT = Path("data/optimized_strategies.json")

_WORKER_ENGINE: VirtualMatchEngine | None = None


def _init_worker() -> None:
    """Initialize a per-process VirtualMatchEngine once."""
    global _WORKER_ENGINE
    _WORKER_ENGINE = VirtualMatchEngine(
        catalog=load_full_catalog(),
        heroes=load_heroes(),
    )


def _get_worker_engine() -> VirtualMatchEngine:
    if _WORKER_ENGINE is None:
        _init_worker()
    assert _WORKER_ENGINE is not None
    return _WORKER_ENGINE


def _eval_task(task: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a single (hero, rank, StrategyConfig) task in a worker process."""
    engine = _get_worker_engine()
    hero: str = task["hero"]
    rank: str = task["rank"]
    n_matches: int = task["n_matches"]
    base_seed: int = task["base_seed"]
    cfg = StrategyConfig.model_validate(task["config"])
    report: BatchReport = engine.run_batch(
        hero=hero,
        n_matches=n_matches,
        rank=rank,
        base_seed=base_seed,
        strategy=cfg,
    )
    return {
        "hero": hero,
        "rank": rank,
        "label": task["label"],
        "config": cfg.model_dump(),
        "metrics": {
            "perfect_run_rate": report.perfect_run_rate,
            "match_win_rate": report.match_win_rate,
            "r1_r5_win_rate": report.r1_r5_win_rate,
            "avg_round_win_rate": report.avg_round_win_rate,
            "avg_trophies": report.avg_trophies,
            "avg_star_hits": report.avg_star_hits,
            "avg_crafts": report.avg_crafts,
            "avg_stamina_starved_ticks": report.avg_stamina_starved_ticks,
        },
    }


def _objective_tuple(metrics: dict[str, float]) -> tuple[float, float, float, float]:
    return (
        metrics["perfect_run_rate"],
        metrics["match_win_rate"],
        metrics["r1_r5_win_rate"],
        metrics["avg_trophies"],
    )


def _is_dominated(a: dict[str, float], b: dict[str, float]) -> bool:
    """Return True if metrics `a` is strictly dominated by `b` on primary objectives."""
    keys = ("perfect_run_rate", "match_win_rate", "r1_r5_win_rate", "avg_trophies")
    ge_all = all(b[k] >= a[k] for k in keys)
    gt_one = any(b[k] > a[k] for k in keys)
    return ge_all and gt_one


def compute_pareto_front(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter evaluated candidates to the non-dominated Pareto front."""
    front: list[dict[str, Any]] = []
    for cand in results:
        m_a = cand["metrics"]
        if not any(_is_dominated(m_a, other["metrics"]) for other in results if other is not cand):
            front.append(cand)
    front.sort(key=lambda r: _objective_tuple(r["metrics"]), reverse=True)
    return front


def build_candidate_configs(hero: str, rank: str) -> list[tuple[str, StrategyConfig]]:
    """Build deterministic StrategyConfig candidates for a (hero, rank) pair."""
    base = StrategyConfig(name=f"{hero}_{rank}_baseline", use_cpsat=True)
    param_grid: list[tuple[str, list[Any]]] = [
        ("target_bag_cells", [28, 34, 40, 46]),
        ("bag_priority_until_round", [7, 10, 12, 14]),
        ("max_rerolls_per_round", [0, 1, 2, 3]),
        ("max_stamina_ratio", [1.05, 1.20, 1.35, 1.50]),
        ("stamina_overdraft_penalty", [4.0, 8.0, 14.0, 20.0]),
        ("enable_sell_weak", [True, False]),
        ("cpsat_every_n_rounds", [1, 2, 4]),
    ]
    candidates: list[tuple[str, StrategyConfig]] = [("baseline", base)]
    seen: set[str] = {base.model_dump_json(exclude={"name"})}
    idx = 1
    for param, values in param_grid:
        for val in values:
            cand = base.model_copy(
                update={param: val, "name": f"{hero}_{rank}_cand_{idx}"}
            )
            sig = cand.model_dump_json(exclude={"name"})
            if sig in seen:
                continue
            seen.add(sig)
            candidates.append((f"{param}={val}", cand))
            idx += 1
    return candidates


def run_offline_sweep(
    heroes: tuple[str, ...] = DEFAULT_HEROES,
    ranks: tuple[str, ...] = DEFAULT_RANKS,
    n_matches: int = 30,
    base_seed: int = 42,
    workers: int | None = None,
    output_path: Path | None = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    """Run multi-core offline parameter sweep and optionally write JSON output."""
    t0 = time.perf_counter()
    max_workers = workers if workers is not None else max(1, min(os.cpu_count() or 4, 12))

    tasks: list[dict[str, Any]] = []
    for hero in heroes:
        for rank in ranks:
            for label, cfg in build_candidate_configs(hero, rank):
                tasks.append(
                    {
                        "hero": hero,
                        "rank": rank,
                        "n_matches": n_matches,
                        "base_seed": base_seed,
                        "label": label,
                        "config": cfg.model_dump(),
                    }
                )

    evaluated: list[dict[str, Any]]
    if max_workers == 1:
        _init_worker()
        evaluated = [_eval_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as pool:
            evaluated = list(pool.map(_eval_task, tasks))

    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in evaluated:
        by_pair.setdefault((item["hero"], item["rank"]), []).append(item)

    results_by_hero: dict[str, dict[str, Any]] = {}
    for hero in heroes:
        results_by_hero[hero] = {}
        for rank in ranks:
            group = by_pair[(hero, rank)]
            baseline_item = next(x for x in group if x["label"] == "baseline")
            pareto = compute_pareto_front(group)
            best_item = pareto[0]
            b_m = baseline_item["metrics"]
            o_m = best_item["metrics"]
            results_by_hero[hero][rank] = {
                "baseline_metrics": b_m,
                "best_label": best_item["label"],
                "best_config": best_item["config"],
                "best_metrics": o_m,
                "deltas": {
                    "perfect_run_rate_delta": round(
                        o_m["perfect_run_rate"] - b_m["perfect_run_rate"], 4
                    ),
                    "match_win_rate_delta": round(
                        o_m["match_win_rate"] - b_m["match_win_rate"], 4
                    ),
                    "r1_r5_win_rate_delta": round(
                        o_m["r1_r5_win_rate"] - b_m["r1_r5_win_rate"], 4
                    ),
                    "trophy_delta": round(o_m["avg_trophies"] - b_m["avg_trophies"], 2),
                },
                "pareto_front": [
                    {
                        "label": p["label"],
                        "metrics": p["metrics"],
                        "config": p["config"],
                    }
                    for p in pareto
                ],
                "evaluations": len(group),
            }

    elapsed_s = round(time.perf_counter() - t0, 3)
    payload: dict[str, Any] = {
        "metadata": {
            "generated_at": datetime.now(UTC).isoformat(),
            "base_seed": base_seed,
            "n_matches": n_matches,
            "workers": max_workers,
            "heroes": list(heroes),
            "ranks": list(ranks),
            "total_evaluations": len(evaluated),
            "elapsed_s": elapsed_s,
        },
        "strategies": results_by_hero,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-core offline StrategyConfig sweep for Backpack Brawl."
    )
    parser.add_argument("--heroes", nargs="+", default=list(DEFAULT_HEROES))
    parser.add_argument("--ranks", nargs="+", default=list(DEFAULT_RANKS))
    parser.add_argument("--n-matches", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    payload = run_offline_sweep(
        heroes=tuple(args.heroes),
        ranks=tuple(args.ranks),
        n_matches=args.n_matches,
        base_seed=args.base_seed,
        workers=args.workers,
        output_path=args.output,
    )
    meta = payload["metadata"]
    print(
        f"Sweep complete: {meta['total_evaluations']} evals across "
        f"{meta['workers']} workers in {meta['elapsed_s']}s -> {args.output}"
    )


if __name__ == "__main__":
    main()
