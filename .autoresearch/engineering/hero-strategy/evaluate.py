#!/usr/bin/env python3
"""Fixed deterministic evaluator for hero_strategy.py autoresearch loop.

DO NOT MODIFY after experiments start — changing this invalidates comparisons.
Runs VirtualMatchEngine.run_batch(hero="ronan", n_matches=40, base_seed=42, rank="heroic")
and emits `composite_score` (maximizing match_win_rate, tie-breaking by avg_trophies).
"""

from __future__ import annotations

import argparse
import sys

from backpack_brawl_bot.sim.engine import VirtualMatchEngine


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate hero_strategy.py via VirtualMatchEngine.")
    parser.add_argument("--hero", default="ronan", help="Hero to evaluate (default: ronan).")
    parser.add_argument("--matches", type=int, default=40, help="Number of deterministic matches.")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
    parser.add_argument("--rank", default="heroic", help="Ghost opponent rank tier.")
    args = parser.parse_args()

    engine = VirtualMatchEngine()
    report = engine.run_batch(
        hero=args.hero,
        n_matches=args.matches,
        base_seed=args.seed,
        rank=args.rank,
    )

    # Lexicographic score: 1 match win = 1/n_matches (>= 0.025 for n=40),
    # while avg_trophies / 10000.0 <= 0.0015, so avg_trophies strictly breaks ties.
    composite = report.match_win_rate + (report.avg_trophies / 10000.0)

    print(f"hero: {report.hero}")
    print(f"rank: {report.rank}")
    print(f"n_matches: {report.n_matches}")
    print(f"match_win_rate: {report.match_win_rate:.4f}")
    print(f"avg_trophies: {report.avg_trophies:.2f}")
    print(f"r1_r5_win_rate: {report.r1_r5_win_rate:.4f}")
    print(f"avg_stamina_starved_ticks: {report.avg_stamina_starved_ticks:.2f}")
    print(f"elapsed_s: {report.elapsed_s:.3f}")
    print(f"composite_score: {composite:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
