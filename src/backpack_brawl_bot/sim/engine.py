"""Virtual match engine for fast deterministic simulation and strategy comparison."""

from __future__ import annotations

import inspect
import random
import statistics
import time
from typing import Any

from pydantic import BaseModel, Field

from backpack_brawl_bot.models import (
    Catalog,
    Coord,
    CPStatReport,
    HeroDef,
    ItemDef,
    PlacedItem,
    PlacementSolution,
    ShopOffer,
    load_full_catalog,
    load_heroes,
    rotate_cells,
    unique_rotations,
)
from backpack_brawl_bot.sim.combat import simulate_combat
from backpack_brawl_bot.sim.ghosts import RARITY_ORDER, generate_ghost_board
from backpack_brawl_bot.solver import PlacementSolver, compute_board_stats
from backpack_brawl_bot.solver.hero_strategy import score_hero_offer
from backpack_brawl_bot.state import PersistentBoardTracker
from backpack_brawl_bot.vision.tooltip import ItemTooltip


class StrategyConfig(BaseModel):
    """Configuration for a virtual match strategy."""

    name: str = "cpsat_default"
    use_cpsat: bool = True
    cpsat_time_limit_s: float = 0.025
    cpsat_workers: int = 1
    cpsat_max_items: int = 12
    cpsat_every_n_rounds: int = 4
    cpsat_max_solves_per_match: int = 3
    stamina_overdraft_penalty: float = 8.0
    use_stamina_guard: bool = True
    max_stamina_ratio: float = 1.20
    target_bag_cells: int = 44
    bag_priority_until_round: int = 10
    enable_sell_weak: bool = True
    max_rerolls_per_round: int = 1
    reroll_cost: int = 2
    target_trophies: int = 15
    max_rounds: int = 25
    live_placement_failure_rate: float = 0.0


class RoundTrace(BaseModel):
    """Per-round telemetry captured when `include_trace=True`."""

    round_num: int
    won: bool
    trophies: int
    lives: int
    gold_end: int
    unlocked_cells: int
    placed_count: int
    crafts_completed: int
    active_star_hits: int
    stamina_starved_ticks: int
    combat_duration_s: float
    player_hp_remaining: float
    opponent_hp_remaining: float
    solve_ms: float
    cpstat: CPStatReport | None = None


class MatchResult(BaseModel):
    """Outcome and metrics for a single simulated match."""

    hero: str
    rank: str
    seed: int
    strategy_name: str
    won_match: bool
    perfect_run: bool = False
    trophies: int
    lives_remaining: int
    rounds_played: int
    round_wins: int
    round_losses: int
    round_win_rate: float
    r1_r5_wins: int = 0
    r1_r5_rounds: int = 0
    r1_r5_win_rate: float = 0.0
    crafts_completed: int
    max_unlocked_cells: int
    avg_active_star_hits: float
    total_stamina_starved_ticks: int
    total_solve_ms: float
    elapsed_ms: float
    final_cpstat: CPStatReport | None = None
    trace: list[RoundTrace] = Field(default_factory=list)


class BatchReport(BaseModel):
    """Aggregated statistics across `n_matches` simulated matches."""

    hero: str
    rank: str
    strategy_name: str
    n_matches: int
    base_seed: int
    match_win_rate: float
    perfect_run_rate: float = 0.0
    r1_r5_win_rate: float = 0.0
    trophy_distribution: dict[int, int] = Field(default_factory=dict)
    avg_trophies: float
    median_trophies: float
    avg_round_win_rate: float
    avg_rounds_played: float
    avg_crafts: float
    avg_unlocked_cells: float
    avg_star_hits: float
    avg_stamina_starved_ticks: float
    avg_solve_ms_per_match: float
    elapsed_s: float
    sample_trace: list[RoundTrace] = Field(default_factory=list)


class CompareReport(BaseModel):
    """Head-to-head comparison between two strategies on identical seeds."""

    hero: str
    rank: str
    n_matches: int
    base_seed: int
    strategy_a: BatchReport
    strategy_b: BatchReport
    trophy_delta: float
    match_win_rate_delta: float
    perfect_run_rate_delta: float = 0.0
    r1_r5_win_rate_delta: float = 0.0
    round_win_rate_delta: float
    star_hits_delta: float
    crafts_delta: float = 0.0
    elapsed_s: float


def _item_stamina_rate(item_def: ItemDef) -> float:
    """Estimate stamina/sec demand for an item."""
    stam = float(getattr(item_def, "stamina_cost", 0.0))
    if stam <= 0.0:
        tags_lower = {t.lower() for t in item_def.tags}
        if "weapon" in tags_lower:
            stam = 0.5 if ("fast" in tags_lower or "dagger" in tags_lower) else 1.0
        else:
            return 0.0
    cd = float(getattr(item_def, "cooldown", 0.0))
    if cd <= 0.0:
        cd = 2.2
    return stam / max(0.5, cd)


def _shop_rarity_weight(rarity: str, round_num: int) -> float:
    """Shop rarity curve by round."""
    tier = RARITY_ORDER.get(rarity.strip().lower(), 1)
    if tier >= 3 and round_num < 3:
        return 0.03
    if tier >= 4 and round_num < 6:
        return 0.01
    target = min(4.2, max(0.0, (round_num - 1) * 0.26))
    dist = abs(tier - target)
    return max(0.06, 1.0 / (1.0 + dist * dist * 1.25))


def _find_adjacent_expansion_cells(
    mask: list[list[bool]],
    shape_cells: tuple[Coord, ...],
    rows: int,
    cols: int,
) -> list[Coord]:
    """Find a cluster of locked cells adjacent to the unlocked region to unlock for a bag."""
    target_n = max(2, len(shape_cells))
    center_r = (rows - 1) / 2.0
    center_c = (cols - 1) / 2.0

    frontier: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            if mask[r][c]:
                continue
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and mask[nr][nc]:
                    frontier.append((r, c))
                    break

    if not frontier:
        return []

    # Sort frontier closest to board center for compact contiguous expansion
    frontier.sort(key=lambda rc: (abs(rc[0] - center_r) + abs(rc[1] - center_c), rc[0], rc[1]))
    chosen: list[tuple[int, int]] = []
    chosen_set: set[tuple[int, int]] = set()

    # BFS-like growth from the best frontier seed
    queue = [frontier[0]]
    while queue and len(chosen) < target_n:
        curr = queue.pop(0)
        if curr in chosen_set or mask[curr[0]][curr[1]]:
            continue
        chosen.append(curr)
        chosen_set.add(curr)
        r, c = curr
        nbrs = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not mask[nr][nc] and (nr, nc) not in chosen_set:
                nbrs.append((nr, nc))
        nbrs.sort(key=lambda rc: (abs(rc[0] - center_r) + abs(rc[1] - center_c), rc[0], rc[1]))
        queue.extend(nbrs)

    # Top up from remaining frontier if cluster was smaller than target_n
    for rc in frontier:
        if len(chosen) >= target_n:
            break
        if rc not in chosen_set:
            chosen.append(rc)
            chosen_set.add(rc)

    return [Coord(row=r, col=c) for r, c in chosen]


def _greedy_place_all(
    tracker: PersistentBoardTracker,
    catalog: Catalog,
) -> PlacementSolution:
    """Fast first-fit placement (no star/recipe/bag optimization) for `--no-cpsat` baseline."""
    t0 = time.perf_counter()
    mask = tracker.unlocked_mask
    rows, cols = tracker.rows, tracker.cols
    occupied: set[tuple[int, int]] = set()
    placements: list[PlacedItem] = []
    unplaced: list[str] = []

    items_to_place: list[tuple[str, str]] = [
        (ti.instance_id, ti.item_id) for ti in tracker.placed_items
    ]
    for idx, sid in enumerate(tracker.storage_items):
        items_to_place.append((f"storage_{idx}_{sid}", sid))

    for inst_id, item_id in items_to_place:
        item_def = catalog.items.get(item_id)
        if item_def is None or item_def.is_bag or not item_def.cells:
            unplaced.append(inst_id)
            continue
        placed_one = False
        for rot in unique_rotations(item_def.cells, item_def.stars):
            rcells = rotate_cells(item_def.cells, rot)
            max_r = max(c.row for c in rcells)
            max_c = max(c.col for c in rcells)
            for r in range(rows - max_r):
                for c in range(cols - max_c):
                    abs_rc = [(r + dc.row, c + dc.col) for dc in rcells]
                    if all(mask[rr][cc] and (rr, cc) not in occupied for rr, cc in abs_rc):
                        placements.append(
                            PlacedItem(
                                instance_id=inst_id,
                                item_id=item_id,
                                origin=Coord(row=r, col=c),
                                rotation=rot,
                            )
                        )
                        occupied.update(abs_rc)
                        placed_one = True
                        break
                if placed_one:
                    break
            if placed_one:
                break
        if not placed_one:
            unplaced.append(inst_id)

    return PlacementSolution(
        status="GREEDY",
        objective_value=0.0,
        placements=placements,
        unplaced_instance_ids=unplaced,
        active_star_hits=0,
        craft_pairs=[],
        solve_ms=(time.perf_counter() - t0) * 1000.0,
    )


class VirtualMatchEngine:
    """Fast deterministic virtual match engine for Backpack Brawl."""

    def __init__(
        self,
        catalog: Catalog | None = None,
        heroes: dict[str, HeroDef] | None = None,
    ) -> None:
        self.catalog = catalog if catalog is not None else load_full_catalog()
        self.heroes = heroes if heroes is not None else load_heroes()
        self._recipe_partners: dict[str, list[tuple[str, float]]] = {}
        for recipe in self.catalog.recipes.values():
            a, b = recipe.ingredients
            self._recipe_partners.setdefault(a, []).append((b, recipe.craft_bonus))
            self._recipe_partners.setdefault(b, []).append((a, recipe.craft_bonus))
        self._hero_pools: dict[str, tuple[list[ItemDef], list[ItemDef]]] = {}
        self._shop_weights_cache: dict[tuple[str, int], list[float]] = {}

    def _resolve_hero(self, hero: str) -> tuple[str, HeroDef | None]:
        key = hero.strip().lower()
        if key in self.heroes:
            return key, self.heroes[key]
        for k, v in self.heroes.items():
            if v.name.strip().lower() == key:
                return k, v
        return key, None

    def _get_pools(self, hero_key: str) -> tuple[list[ItemDef], list[ItemDef]]:
        """Return (non_bag_items, bag_items) eligible for `hero_key`."""
        cached = self._hero_pools.get(hero_key)
        if cached is not None:
            return cached
        non_bags: list[ItemDef] = []
        bags: list[ItemDef] = []
        for it in self.catalog.items.values():
            item_hero = str(getattr(it, "hero", "Shared")).strip().lower()
            if item_hero not in ("", "shared", "neutral", hero_key):
                continue
            if it.is_bag:
                bags.append(it)
            elif it.cells:
                non_bags.append(it)
        if not non_bags:
            non_bags = [it for it in self.catalog.items.values() if not it.is_bag and it.cells]
        if not bags:
            bags = [it for it in self.catalog.items.values() if it.is_bag]
        non_bags.sort(key=lambda it: it.id)
        bags.sort(key=lambda it: it.id)
        self._hero_pools[hero_key] = (non_bags, bags)
        return non_bags, bags

    def _roll_shop(
        self,
        hero_key: str,
        hero_def: HeroDef | None,
        round_num: int,
        unlocked_cells: int,
        rng: random.Random,
    ) -> list[ShopOffer]:
        """Generate 5 deterministic shop offers for the current round."""
        non_bags, bags = self._get_pools(hero_key)
        sale_chance = float(hero_def.sale_chance) if hero_def is not None else 0.15
        w_key = (hero_key, round_num)
        weights = self._shop_weights_cache.get(w_key)
        if weights is None:
            weights = [_shop_rarity_weight(it.rarity, round_num) for it in non_bags]
            self._shop_weights_cache[w_key] = weights

        offers: list[ShopOffer] = []
        # Slot 0 has a high chance to be a bag when board is not yet large
        bag_slot_prob = 0.65 if unlocked_cells < 30 else (0.35 if unlocked_cells < 45 else 0.10)
        for slot in range(5):
            if slot == 0 and bags and rng.random() < bag_slot_prob:
                chosen = rng.choice(bags)
            else:
                chosen = rng.choices(non_bags, weights=weights, k=1)[0]
            on_sale = rng.random() < sale_chance
            cost = max(1, (chosen.cost + 1) // 2) if on_sale else chosen.cost
            offers.append(
                ShopOffer(
                    slot_index=slot,
                    item_id=chosen.id,
                    cost=cost,
                    on_sale=on_sale,
                    locked=False,
                    confidence=1.0,
                )
            )
        return offers

    def _score_offer(
        self,
        offer: ShopOffer,
        tracker: PersistentBoardTracker,
        hero_def: HeroDef | None,
        strategy: StrategyConfig,
        owned_ids: set[str],
        owned_tags: set[str],
        *,
        precomputed_board: tuple[int, int, list[str], int, float] | None = None,
    ) -> float:
        """Score a shop offer through the live hero_strategy.score_hero_offer pipeline."""
        del owned_tags
        if offer.item_id is None or offer.item_id not in self.catalog.items:
            return -999.0
        item_def = self.catalog.get_item(offer.item_id)
        cost = offer.cost if offer.cost is not None else item_def.cost
        tags_lower = {t.lower() for t in item_def.tags}

        if item_def.is_bag:
            category = "bag"
        elif "weapon" in tags_lower or float(item_def.stamina_cost or 0.0) > 0.0:
            category = "weapon"
        elif "armor" in tags_lower:
            category = "armor"
        elif "food" in tags_lower:
            category = "food"
        elif "potion" in tags_lower:
            category = "potion"
        else:
            category = "accessory"

        has_craft = bool(self._recipe_partners.get(item_def.id))
        tooltip = ItemTooltip(
            name=item_def.name,
            category=category,
            rarity=item_def.rarity.strip().lower() or "common",
            is_bag=item_def.is_bag,
            stamina_cost=float(item_def.stamina_cost or 0.0),
            has_craft=has_craft,
        )

        if precomputed_board is not None:
            unlocked, empty_cells, board_item_ids, weapons_count, stam_demand = precomputed_board
        else:
            unlocked = tracker.unlocked_cell_count()
            items_map = self.catalog.items
            occupied = sum(
                len(items_map[ti.item_id].cells) if ti.item_id in items_map else 1
                for ti in tracker.placed_items
            )
            empty_cells = max(0, unlocked - occupied)
            board_item_ids = [ti.item_id for ti in tracker.placed_items] + list(tracker.storage_items)
            if not board_item_ids and owned_ids:
                board_item_ids = list(owned_ids)
            weapons_count = tracker.weapon_count(self.catalog)
            stam_demand = tracker.stamina_demand_per_sec(self.catalog)

        score, _reason = score_hero_offer(
            tracker.hero,
            tooltip=tooltip,
            item_id=item_def.id,
            cost=int(cost),
            on_sale=offer.on_sale,
            round_num=tracker.round_num,
            unlocked_cells=unlocked,
            weapons_count=weapons_count,
            empty_cells=empty_cells,
            board_item_ids=board_item_ids,
            catalog=self.catalog,
            stamina_demand_per_sec=stam_demand,
            stamina_regen=float(hero_def.stamina_regen) if hero_def is not None else None,
            target_bag_cells=strategy.target_bag_cells,
            bag_priority_until_round=strategy.bag_priority_until_round,
            max_stamina_ratio=strategy.max_stamina_ratio if strategy.use_stamina_guard else 99.0,
            stamina_overdraft_penalty=(
                strategy.stamina_overdraft_penalty if strategy.use_stamina_guard else 0.0
            ),
            gold=tracker.gold,
        )
        return float(score)

    def _sell_weakest_item(
        self,
        tracker: PersistentBoardTracker,
        needed_cells: int,
    ) -> int:
        """Sell the weakest non-recipe placed item to free cells and gold. Returns refund."""
        if len(tracker.placed_items) <= 2:
            return 0
        owned_ids = {ti.item_id for ti in tracker.placed_items}
        best_victim = None
        best_score = float("inf")

        for ti in tracker.placed_items:
            item_def = self.catalog.items.get(ti.item_id)
            if item_def is None:
                continue
            # Do not sell an item that is part of an active craft pair
            partners = self._recipe_partners.get(ti.item_id, ())
            if any(p_id in owned_ids for p_id, _ in partners):
                continue
            # Prefer selling low power-per-cell items
            cell_count = max(1, len(item_def.cells))
            val = item_def.base_power / cell_count
            if cell_count >= needed_cells:
                val -= 1.0
            if val < best_score:
                best_score = val
                best_victim = ti

        if best_victim is None:
            return 0
        return tracker.record_sell(instance_id=best_victim.instance_id, catalog=self.catalog)

    def _solve_board(
        self,
        solver: PlacementSolver,
        tracker: PersistentBoardTracker,
        hero_def: HeroDef | None,
        strategy: StrategyConfig,
        solver_supports_stamina: bool,
        solver_supports_prior: bool,
        *,
        fast_greedy: bool = False,
    ) -> PlacementSolution:
        """Solve board layout using CP-SAT, fast synergy-greedy, or first-fit baseline."""
        if not strategy.use_cpsat:
            sol = _greedy_place_all(tracker, self.catalog)
            if sol.placements:
                tracker.apply_solution(sol, catalog=self.catalog)
            return sol

        grid = tracker.to_grid_state()
        frozen_placed: list[PlacedItem] = []

        # Keep CP-SAT and fast-greedy fast on large boards by prioritizing craft/star/weapon/armor items.
        if len(grid.placed_items) > strategy.cpsat_max_items:
            owned_ids = {p.item_id for p in grid.placed_items}

            def _priority(p: PlacedItem) -> tuple[int, int, int, float]:
                it = self.catalog.items.get(p.item_id)
                if it is None:
                    return (0, 0, 0, 0.0)
                has_craft = int(
                    any(partner in owned_ids for partner, _ in self._recipe_partners.get(it.id, ()))
                )
                has_stars = int(bool(it.stars))
                tags_lower = {t.lower() for t in it.tags}
                is_core = int(bool(tags_lower & {"weapon", "armor", "shield", "melee", "ranged"}))
                return (has_craft, has_stars, is_core, it.base_power)

            ranked = sorted(grid.placed_items, key=_priority, reverse=True)
            active_placed = ranked[: strategy.cpsat_max_items]
            frozen_placed = ranked[strategy.cpsat_max_items :]

            sub_mask = [row[:] for row in grid.unlocked_mask]
            for fp in frozen_placed:
                it = self.catalog.items.get(fp.item_id)
                if it is None:
                    continue
                for cell in fp.occupied_cells(it):
                    if 0 <= cell.row < grid.rows and 0 <= cell.col < grid.cols:
                        sub_mask[cell.row][cell.col] = False

            solve_grid = grid.model_copy(
                update={
                    "unlocked_mask": sub_mask,
                    "placed_items": active_placed,
                    "storage_items": [],
                }
            )
        else:
            solve_grid = grid

        kwargs: dict[str, Any] = {}
        if solver_supports_stamina:
            regen = float(hero_def.stamina_regen) if hero_def is not None else 1.1
            kwargs["stamina_regen"] = (
                regen * strategy.max_stamina_ratio if strategy.use_stamina_guard else None
            )
            kwargs["stamina_overdraft_penalty"] = strategy.stamina_overdraft_penalty
        if solver_supports_prior and solve_grid.placed_items:
            kwargs["prior_placements"] = solve_grid.placed_items

        sol = (
            solver.solve_greedy(solve_grid, self.catalog, **kwargs)
            if fast_greedy
            else solver.solve(solve_grid, self.catalog, **kwargs)
        )
        if sol.status in ("OPTIMAL", "FEASIBLE") and sol.placements:
            combined_placements = list(frozen_placed) + list(sol.placements)
            merged_sol = sol.model_copy(update={"placements": combined_placements})
            tracker.apply_solution(merged_sol, catalog=self.catalog)
            # Pack any remaining storage items into leftover free cells so nothing sits idle
            if tracker.storage_items:
                self._pack_storage_into_free_cells(tracker)
            return merged_sol

        # Never wipe the board on a CP-SAT timeout; fall back to greedy packing.
        fallback = _greedy_place_all(tracker, self.catalog)
        if fallback.placements:
            tracker.apply_solution(fallback, catalog=self.catalog)
        return PlacementSolution(
            status=sol.status,
            objective_value=fallback.objective_value,
            placements=fallback.placements,
            unplaced_instance_ids=fallback.unplaced_instance_ids,
            active_star_hits=fallback.active_star_hits,
            craft_pairs=fallback.craft_pairs,
            solve_ms=sol.solve_ms,
        )

    def _pack_storage_into_free_cells(self, tracker: PersistentBoardTracker) -> None:
        """Greedily move any items sitting in `tracker.storage_items` onto free board cells."""
        if not tracker.storage_items:
            return
        mask = tracker.unlocked_mask
        rows, cols = tracker.rows, tracker.cols
        occupied: set[tuple[int, int]] = set()
        for ti in tracker.placed_items:
            for cell in ti.occupied_cells(self.catalog):
                occupied.add((cell.row, cell.col))

        for item_id in list(tracker.storage_items):
            item_def = self.catalog.items.get(item_id)
            if item_def is None or item_def.is_bag or not item_def.cells:
                continue
            placed_one = False
            for rot in unique_rotations(item_def.cells, item_def.stars):
                rcells = rotate_cells(item_def.cells, rot)
                rcells_rc = tuple((dc.row, dc.col) for dc in rcells)
                max_r = max(dr for dr, _ in rcells_rc)
                max_c = max(dc for _, dc in rcells_rc)
                for r in range(rows - max_r):
                    for c in range(cols - max_c):
                        ok = True
                        for dr, dc in rcells_rc:
                            rr, cc = r + dr, c + dc
                            if not mask[rr][cc] or (rr, cc) in occupied:
                                ok = False
                                break
                        if ok:
                            tracker.record_storage_remove(
                                item_id,
                                dst_origin=Coord(row=r, col=c),
                                dst_rotation=rot,
                                catalog=self.catalog,
                            )
                            for dr, dc in rcells_rc:
                                occupied.add((r + dr, c + dc))
                            placed_one = True
                            break
                    if placed_one:
                        break
                if placed_one:
                    break

    def _owned_craft_pairs(self, tracker: PersistentBoardTracker) -> tuple[tuple[str, str], ...]:
        """Return sorted distinct craftable pairs currently owned."""
        owned_counts: dict[str, int] = {}
        for ti in tracker.placed_items:
            owned_counts[ti.item_id] = owned_counts.get(ti.item_id, 0) + 1
        for sid in tracker.storage_items:
            owned_counts[sid] = owned_counts.get(sid, 0) + 1
        pairs: set[tuple[str, str]] = set()
        for iid, cnt in owned_counts.items():
            for partner_id, _ in self._recipe_partners.get(iid, ()):
                if partner_id in owned_counts and (partner_id != iid or cnt >= 2):
                    a, b = (iid, partner_id) if iid <= partner_id else (partner_id, iid)
                    pairs.add((a, b))
        return tuple(sorted(pairs))

    def run_match(
        self,
        hero: str,
        rank: str = "heroic",
        seed: int = 0,
        strategy: StrategyConfig | None = None,
        include_trace: bool = False,
    ) -> MatchResult:
        """Simulate one full deterministic match to 15 trophies or 0 lives."""
        t_start = time.perf_counter()
        strat = strategy if strategy is not None else StrategyConfig()
        hero_key, hero_def = self._resolve_hero(hero)
        rng = random.Random(seed)

        tracker = PersistentBoardTracker.for_hero(hero_key, self.catalog, heroes=self.heroes)
        start_lives = tracker.lives
        solver = PlacementSolver(
            time_limit_s=strat.cpsat_time_limit_s,
            num_search_workers=strat.cpsat_workers,
        )
        solver_sig = inspect.signature(solver.solve).parameters
        solver_supports_stamina = "stamina_regen" in solver_sig
        solver_supports_prior = "prior_placements" in solver_sig

        round_wins = 0
        round_losses = 0
        r1_r5_wins = 0
        r1_r5_rounds = 0
        total_crafts = 0
        total_star_hits = 0
        total_starved_ticks = 0
        total_solve_ms = 0.0
        cpsat_solves_used = 0
        max_unlocked = tracker.unlocked_cell_count()
        traces: list[RoundTrace] = []
        last_board_sig: tuple[Any, ...] | None = None
        last_craft_sig: tuple[tuple[str, str], ...] = ()
        last_unlocked_cells = tracker.unlocked_cell_count()
        last_star_sig: tuple[str, ...] = ()
        last_solution: PlacementSolution | None = None

        for round_num in range(1, strat.max_rounds + 1):
            if tracker.trophies >= strat.target_trophies or tracker.lives <= 0:
                break

            # 1. Shop phase (with optional reroll)
            rerolls_used = 0
            while True:
                offers = self._roll_shop(
                    hero_key,
                    hero_def,
                    round_num,
                    tracker.unlocked_cell_count(),
                    rng,
                )
                bought_any = False
                # Rank offers (precompute unchanging board metrics once per roll)
                owned_ids = {ti.item_id for ti in tracker.placed_items}
                owned_ids.update(tracker.storage_items)
                items_map = self.catalog.items
                roll_unlocked = tracker.unlocked_cell_count()
                roll_occupied = sum(
                    len(items_map[ti.item_id].cells) if ti.item_id in items_map else 1
                    for ti in tracker.placed_items
                )
                roll_empty = max(0, roll_unlocked - roll_occupied)
                roll_board_ids = [ti.item_id for ti in tracker.placed_items] + list(tracker.storage_items)
                if not roll_board_ids and owned_ids:
                    roll_board_ids = list(owned_ids)
                precomputed_board = (
                    roll_unlocked,
                    roll_empty,
                    roll_board_ids,
                    tracker.weapon_count(self.catalog),
                    tracker.stamina_demand_per_sec(self.catalog),
                )
                scored = [
                    (
                        self._score_offer(
                            offer,
                            tracker,
                            hero_def,
                            strat,
                            owned_ids,
                            set(),
                            precomputed_board=precomputed_board,
                        ),
                        offer,
                    )
                    for offer in offers
                ]
                scored.sort(key=lambda pair: pair[0], reverse=True)

                for score, offer in scored:
                    if score <= 0.5 or offer.item_id is None:
                        continue
                    item_def = self.catalog.get_item(offer.item_id)
                    cost = offer.cost if offer.cost is not None else item_def.cost

                    if item_def.is_bag:
                        if cost > tracker.gold:
                            continue
                        new_cells = _find_adjacent_expansion_cells(
                            tracker.unlocked_mask,
                            item_def.cells,
                            tracker.rows,
                            tracker.cols,
                        )
                        if new_cells:
                            tracker.record_bag_expansion(
                                new_cells,
                                bonus_tags=item_def.bag_bonus_tags,
                                bonus_value=item_def.bag_bonus_value,
                                cost=cost,
                            )
                            bought_any = True
                        continue

                    # Check free cells; sell weakest item if board is nearly full and upgrade is strong
                    items_map = self.catalog.items
                    occupied_cells = sum(
                        len(items_map[ti.item_id].cells) if ti.item_id in items_map else 1
                        for ti in tracker.placed_items
                    )
                    free_cells = tracker.unlocked_cell_count() - occupied_cells
                    item_cells = max(1, len(item_def.cells))

                    if free_cells < item_cells and strat.enable_sell_weak and score >= 4.0:
                        self._sell_weakest_item(tracker, item_cells)
                        occupied_cells = sum(
                            len(items_map[ti.item_id].cells) if ti.item_id in items_map else 1
                            for ti in tracker.placed_items
                        )
                        free_cells = tracker.unlocked_cell_count() - occupied_cells

                    if cost <= tracker.gold and free_cells >= item_cells:
                        tracker.record_buy(
                            offer.item_id,
                            cost=cost,
                            catalog=self.catalog,
                        )
                        # Optional live-noise modeling: simulate Storage bounce-out at calibrated rate.
                        bounced = (
                            strat.live_placement_failure_rate > 0.0
                            and rng.random() < strat.live_placement_failure_rate
                        )
                        if not bounced:
                            self._pack_storage_into_free_cells(tracker)
                        bought_any = True
                        owned_ids.add(offer.item_id)

                if not bought_any and rerolls_used < strat.max_rerolls_per_round and tracker.gold >= strat.reroll_cost + 3:
                    tracker.gold -= strat.reroll_cost
                    rerolls_used += 1
                    continue
                break

            # 2. Layout optimization (trigger on craft pairs, bag expansions, or star-synergy changes)
            cur_unlocked = tracker.unlocked_cell_count()
            board_sig = (
                cur_unlocked,
                tuple(sorted(ti.item_id for ti in tracker.placed_items)),
                tuple(sorted(tracker.storage_items)),
            )
            craft_sig = self._owned_craft_pairs(tracker)
            star_sig = tuple(
                sorted(
                    iid
                    for iid in (
                        [ti.item_id for ti in tracker.placed_items] + list(tracker.storage_items)
                    )
                    if iid in self.catalog.items and self.catalog.items[iid].stars
                )
            )
            solve_ms = 0.0
            needs_solve = (
                board_sig != last_board_sig
                and len(tracker.placed_items) + len(tracker.storage_items) >= 2
            )
            if needs_solve:
                run_full_cpsat = False
                skip_fast_greedy = False
                if strat.use_cpsat:
                    new_craft_pair = bool(craft_sig) and craft_sig != last_craft_sig
                    bags_changed = cur_unlocked != last_unlocked_cells
                    star_items_changed = star_sig != last_star_sig
                    run_full_cpsat = cpsat_solves_used < strat.cpsat_max_solves_per_match and (
                        round_num == 2
                        or (
                            round_num > 2
                            and (round_num - 2) % max(1, strat.cpsat_every_n_rounds) == 0
                        )
                        or new_craft_pair
                        or (bags_changed and round_num >= 3)
                        or (star_items_changed and round_num <= 5)
                    )
                    skip_fast_greedy = (
                        not run_full_cpsat
                        and round_num > 2
                        and not new_craft_pair
                        and not tracker.storage_items
                    )
                if not skip_fast_greedy:
                    last_solution = self._solve_board(
                        solver,
                        tracker,
                        hero_def,
                        strat,
                        solver_supports_stamina,
                        solver_supports_prior,
                        fast_greedy=(strat.use_cpsat and not run_full_cpsat),
                    )
                    if run_full_cpsat:
                        cpsat_solves_used += 1
                    solve_ms = last_solution.solve_ms
                    total_solve_ms += solve_ms
                last_board_sig = board_sig
                last_craft_sig = craft_sig
                last_unlocked_cells = cur_unlocked
                last_star_sig = star_sig
            elif tracker.storage_items:
                self._pack_storage_into_free_cells(tracker)

            # 3. Apply pending crafts (items placed adjacent by CP-SAT or greedy)
            crafted = tracker.apply_pending_crafts(self.catalog)
            if crafted:
                total_crafts += len(crafted)
                last_craft_sig = self._owned_craft_pairs(tracker)
                last_unlocked_cells = tracker.unlocked_cell_count()
                last_star_sig = tuple(
                    sorted(
                        iid
                        for iid in (
                            [ti.item_id for ti in tracker.placed_items]
                            + list(tracker.storage_items)
                        )
                        if iid in self.catalog.items and self.catalog.items[iid].stars
                    )
                )
                last_board_sig = (
                    last_unlocked_cells,
                    tuple(sorted(ti.item_id for ti in tracker.placed_items)),
                    tuple(sorted(tracker.storage_items)),
                )

            # 4. Generate seeded ghost opponent & simulate combat
            ghost_seed = (seed * 1009 + round_num * 97 + 13) & 0x7FFFFFFF
            combat_seed = (seed * 2027 + round_num * 131 + 29) & 0x7FFFFFFF
            ghost = generate_ghost_board(
                round_num=round_num,
                rank=rank,
                catalog=self.catalog,
                seed=ghost_seed,
                heroes=self.heroes,
            )
            player_grid = tracker.to_grid_state()
            combat = simulate_combat(
                player_grid,
                ghost.grid,
                self.catalog,
                player_hero=hero_def,
                opponent_hero=self.heroes.get(ghost.hero_name.lower()),
                round_num=round_num,
                seed=combat_seed,
                opponent_hp_override=ghost.max_hp,
                opponent_armor_override=ghost.starting_armor,
            )

            if combat.won:
                round_wins += 1
            else:
                round_losses += 1
            if round_num <= 5:
                r1_r5_rounds += 1
                if combat.won:
                    r1_r5_wins += 1
            total_star_hits += combat.player_star_hits
            total_starved_ticks += combat.player_stamina_starved_ticks
            max_unlocked = max(max_unlocked, tracker.unlocked_cell_count())

            gold_income = 9 + min(8, round_num) + (1 if combat.won else 0)
            cpstat = (
                compute_board_stats(player_grid, self.catalog, hero=hero_def, solution=last_solution)
                if include_trace
                else None
            )
            tracker.advance_round(
                won=combat.won,
                gold_income=gold_income,
                catalog=self.catalog,
                cpstat=cpstat.model_dump() if cpstat is not None else None,
            )

            if include_trace:
                traces.append(
                    RoundTrace(
                        round_num=round_num,
                        won=combat.won,
                        trophies=tracker.trophies,
                        lives=tracker.lives,
                        gold_end=tracker.gold,
                        unlocked_cells=tracker.unlocked_cell_count(),
                        placed_count=len(tracker.placed_items),
                        crafts_completed=len(crafted),
                        active_star_hits=combat.player_star_hits,
                        stamina_starved_ticks=combat.player_stamina_starved_ticks,
                        combat_duration_s=combat.duration_s,
                        player_hp_remaining=combat.player_hp_remaining,
                        opponent_hp_remaining=combat.opponent_hp_remaining,
                        solve_ms=round(solve_ms, 2),
                        cpstat=cpstat,
                    )
                )

        rounds_played = round_wins + round_losses
        final_cpstat = compute_board_stats(
            tracker.to_grid_state(),
            self.catalog,
            hero=hero_def,
            solution=last_solution,
        )
        won_match = tracker.trophies >= strat.target_trophies
        perfect_run = won_match and tracker.lives >= start_lives

        return MatchResult(
            hero=hero_key,
            rank=rank.strip().lower(),
            seed=seed,
            strategy_name=strat.name,
            won_match=won_match,
            perfect_run=perfect_run,
            trophies=tracker.trophies,
            lives_remaining=tracker.lives,
            rounds_played=rounds_played,
            round_wins=round_wins,
            round_losses=round_losses,
            round_win_rate=round(round_wins / max(1, rounds_played), 4),
            r1_r5_wins=r1_r5_wins,
            r1_r5_rounds=r1_r5_rounds,
            r1_r5_win_rate=round(r1_r5_wins / max(1, r1_r5_rounds), 4),
            crafts_completed=total_crafts,
            max_unlocked_cells=max_unlocked,
            avg_active_star_hits=round(total_star_hits / max(1, rounds_played), 2),
            total_stamina_starved_ticks=total_starved_ticks,
            total_solve_ms=round(total_solve_ms, 2),
            elapsed_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            final_cpstat=final_cpstat,
            trace=traces,
        )

    def run_batch(
        self,
        hero: str,
        n_matches: int = 50,
        rank: str = "heroic",
        base_seed: int = 42,
        strategy: StrategyConfig | None = None,
        include_sample_trace: bool = False,
    ) -> BatchReport:
        """Run `n_matches` deterministic matches and return aggregated metrics."""
        t0 = time.perf_counter()
        strat = strategy if strategy is not None else StrategyConfig()
        count = max(1, n_matches)
        results: list[MatchResult] = []
        for idx in range(count):
            results.append(
                self.run_match(
                    hero=hero,
                    rank=rank,
                    seed=base_seed + idx,
                    strategy=strat,
                    include_trace=(include_sample_trace and idx == 0),
                )
            )

        trophies_list = [r.trophies for r in results]
        dist_raw: dict[int, int] = {}
        for t in trophies_list:
            dist_raw[t] = dist_raw.get(t, 0) + 1
        trophy_distribution = dict(sorted(dist_raw.items()))
        total_r1_r5_wins = sum(r.r1_r5_wins for r in results)
        total_r1_r5_rounds = sum(r.r1_r5_rounds for r in results)

        return BatchReport(
            hero=results[0].hero,
            rank=results[0].rank,
            strategy_name=strat.name,
            n_matches=count,
            base_seed=base_seed,
            match_win_rate=round(sum(1 for r in results if r.won_match) / count, 4),
            perfect_run_rate=round(sum(1 for r in results if r.perfect_run) / count, 4),
            r1_r5_win_rate=round(total_r1_r5_wins / max(1, total_r1_r5_rounds), 4),
            trophy_distribution=trophy_distribution,
            avg_trophies=round(sum(trophies_list) / count, 2),
            median_trophies=round(float(statistics.median(trophies_list)), 2),
            avg_round_win_rate=round(sum(r.round_win_rate for r in results) / count, 4),
            avg_rounds_played=round(sum(r.rounds_played for r in results) / count, 2),
            avg_crafts=round(sum(r.crafts_completed for r in results) / count, 2),
            avg_unlocked_cells=round(sum(r.max_unlocked_cells for r in results) / count, 2),
            avg_star_hits=round(sum(r.avg_active_star_hits for r in results) / count, 2),
            avg_stamina_starved_ticks=round(
                sum(r.total_stamina_starved_ticks for r in results) / count, 2
            ),
            avg_solve_ms_per_match=round(sum(r.total_solve_ms for r in results) / count, 2),
            elapsed_s=round(time.perf_counter() - t0, 3),
            sample_trace=results[0].trace if include_sample_trace else [],
        )

    def compare_strategies(
        self,
        hero: str,
        strategy_a: StrategyConfig,
        strategy_b: StrategyConfig,
        n_matches: int = 50,
        rank: str = "heroic",
        base_seed: int = 42,
    ) -> CompareReport:
        """Compare `strategy_a` against `strategy_b` on identical seeds."""
        t0 = time.perf_counter()
        rep_a = self.run_batch(
            hero=hero,
            n_matches=n_matches,
            rank=rank,
            base_seed=base_seed,
            strategy=strategy_a,
        )
        rep_b = self.run_batch(
            hero=hero,
            n_matches=n_matches,
            rank=rank,
            base_seed=base_seed,
            strategy=strategy_b,
        )
        return CompareReport(
            hero=rep_a.hero,
            rank=rep_a.rank,
            n_matches=rep_a.n_matches,
            base_seed=base_seed,
            strategy_a=rep_a,
            strategy_b=rep_b,
            trophy_delta=round(rep_a.avg_trophies - rep_b.avg_trophies, 2),
            match_win_rate_delta=round(rep_a.match_win_rate - rep_b.match_win_rate, 4),
            perfect_run_rate_delta=round(rep_a.perfect_run_rate - rep_b.perfect_run_rate, 4),
            r1_r5_win_rate_delta=round(rep_a.r1_r5_win_rate - rep_b.r1_r5_win_rate, 4),
            round_win_rate_delta=round(rep_a.avg_round_win_rate - rep_b.avg_round_win_rate, 4),
            star_hits_delta=round(rep_a.avg_star_hits - rep_b.avg_star_hits, 2),
            crafts_delta=round(rep_a.avg_crafts - rep_b.avg_crafts, 2),
            elapsed_s=round(time.perf_counter() - t0, 3),
        )
