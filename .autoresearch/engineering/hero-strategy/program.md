# autoresearch — hero-strategy

## Goal
Maximize `composite_score` (= `match_win_rate + avg_trophies / 10000.0`, strictly maximizing `match_win_rate` with `avg_trophies` as lexicographic tie-breaker) on `src/backpack_brawl_bot/solver/hero_strategy.py`. Higher is better.

## Evaluation Ground Truth
- Fixed deterministic batch: `VirtualMatchEngine.run_batch(hero="ronan", n_matches=40, base_seed=42, rank="heroic")`.
- Because `sim/engine.py` `_score_offer` now delegates directly to `hero_strategy.score_hero_offer`, every change in `hero_strategy.py` is measured directly in the simulator.
- `match_win_rate` moves in increments of `0.025` (1/40) and `avg_trophies / 10000.0` is in `[0.0, 0.0015]`, so `composite_score` never lets trophies override win rate while breaking all win-rate ties by `avg_trophies`.

## What the Agent Can Change
- Only `src/backpack_brawl_bot/solver/hero_strategy.py` — this is the single file being optimized.
- Keep `ruff check --no-cache src/backpack_brawl_bot/solver/hero_strategy.py` clean and `pytest tests/test_hero_strategy.py tests/test_strategy.py tests/test_intelligence_upgrades.py tests/test_bag_storage_packing.py` passing.

## What the Agent Cannot Change
- `.autoresearch/engineering/hero-strategy/evaluate.py` — read-only ground truth.
- `src/backpack_brawl_bot/sim/engine.py` or `data/` during an experiment loop.
- No new dependencies.
- Never `git push` without Nick's explicit go-ahead (per `AGENTS.md`).

## Strategy
1. First run: establish baseline on `hero_strategy.py` without edits.
2. Runs 1-5: Low-hanging fruit — early-round economy, stamina curve thresholds, weapon-cap transitions, bag priority rounds.
3. Runs 6-15: Systematic one-variable-at-a-time exploration of tier weights, synergy scaling, and craft-path bonuses.
4. Runs 16+: Structural scoring refinements; prune dead or redundant rules that hurt or do not move the metric.

## Simplicity Rule
A small improvement that adds ugly complexity is NOT worth it.
Equal performance with simpler code IS worth it.
Removing code that gets the same or better results is the best outcome.

## Stop When
Run until interrupted by Nick or when no improvement is found across 20 consecutive experiments (then revise this Strategy section).
