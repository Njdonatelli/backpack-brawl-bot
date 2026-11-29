"""OR-Tools CP-SAT backpack placement solver."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass

from ortools.sat.python import cp_model

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    Coord,
    GridState,
    ItemDef,
    PlacedItem,
    PlacementSolution,
    Rotation,
    rotate_cells,
    rotate_stars,
    unique_rotations,
)

SCALE: int = 100


@dataclass(frozen=True)
class _CandidatePlacement:
    """Precomputed legal placement for an item instance."""

    origin: Coord
    rotation: Rotation
    cells: tuple[Coord, ...]
    star_landings: dict[int, Coord]
    static_score: int


def _tags_match(required: tuple[str, ...], item_tags: tuple[str, ...]) -> bool:
    """Return True if `required` is empty or shares at least one tag with `item_tags`."""
    if not required:
        return True
    return any(tag in item_tags for tag in required)


def _generate_candidates(
    item_def: ItemDef,
    grid: GridState,
) -> list[_CandidatePlacement]:
    """Generate all legal placements for `item_def` inside `grid.unlocked_mask`."""
    candidates: list[_CandidatePlacement] = []
    rotations = unique_rotations(item_def.cells, item_def.stars)

    for rot in rotations:
        rcells = rotate_cells(item_def.cells, rot)
        rstars = rotate_stars(item_def.cells, item_def.stars, rot)
        if not rcells:
            continue
        max_r = max(c.row for c in rcells)
        max_c = max(c.col for c in rcells)

        for r in range(grid.rows - max_r):
            for c in range(grid.cols - max_c):
                abs_cells = tuple(Coord(row=r + dc.row, col=c + dc.col) for dc in rcells)
                if not all(grid.unlocked_mask[cell.row][cell.col] for cell in abs_cells):
                    continue

                star_landings: dict[int, Coord] = {}
                for s_idx, star in enumerate(rstars):
                    sr = r + star.row
                    sc = c + star.col
                    if 0 <= sr < grid.rows and 0 <= sc < grid.cols:
                        star_landings[s_idx] = Coord(row=sr, col=sc)

                bag_score = 0.0
                for cell in abs_cells:
                    bonus_entry = grid.bag_bonuses.get((cell.row, cell.col))
                    if bonus_entry is not None:
                        b_tags, b_val = bonus_entry
                        if _tags_match(b_tags, item_def.tags):
                            bag_score += b_val

                static_score = round((item_def.base_power + bag_score) * SCALE)
                candidates.append(
                    _CandidatePlacement(
                        origin=Coord(row=r, col=c),
                        rotation=rot,
                        cells=abs_cells,
                        star_landings=star_landings,
                        static_score=static_score,
                    )
                )
    return candidates


class PlacementSolver:
    """CP-SAT solver for optimal backpack item placement."""

    def __init__(
        self,
        time_limit_s: float = 1.5,
        num_search_workers: int = 4,
    ) -> None:
        self.time_limit_s = time_limit_s
        self.num_search_workers = num_search_workers

    def solve(
        self,
        grid: GridState,
        catalog: Catalog,
        extra_items: list[tuple[str, str]] | None = None,
        stamina_regen: float | None = None,
        stamina_overdraft_penalty: float = 18.0,
        prior_placements: list[PlacedItem] | None = None,
    ) -> PlacementSolution:
        """Solve for optimal non-overlapping placement of owned items."""
        t0 = time.perf_counter()
        owned: list[tuple[str, str]] = [
            (p.instance_id, p.item_id) for p in grid.placed_items
        ]
        for idx, item_id in enumerate(grid.storage_items):
            owned.append((f"storage_{idx}_{item_id}", item_id))
        if extra_items:
            owned.extend(extra_items)

        if not owned or not any(any(row) for row in grid.unlocked_mask):
            return PlacementSolution(
                status="OPTIMAL",
                objective_value=0.0,
                placements=[],
                unplaced_instance_ids=[inst_id for inst_id, _ in owned],
                active_star_hits=0,
                craft_pairs=[],
                solve_ms=(time.perf_counter() - t0) * 1000.0,
            )

        item_defs: list[ItemDef] = [catalog.get_item(item_id) for _, item_id in owned]
        candidates_by_item: list[list[_CandidatePlacement]] = [
            _generate_candidates(item_def, grid) for item_def in item_defs
        ]

        if not any(candidates_by_item):
            return PlacementSolution(
                status="OPTIMAL",
                objective_value=0.0,
                placements=[],
                unplaced_instance_ids=[inst_id for inst_id, _ in owned],
                active_star_hits=0,
                craft_pairs=[],
                solve_ms=(time.perf_counter() - t0) * 1000.0,
            )

        prior_by_id: dict[str, tuple[Coord, Rotation]] = (
            {p.instance_id: (p.origin, p.rotation) for p in prior_placements}
            if prior_placements
            else {}
        )

        model = cp_model.CpModel()
        x_vars: dict[tuple[int, int], cp_model.IntVar] = {}
        item_placed_exprs: dict[int, list[cp_model.IntVar]] = {}
        cell_coverers: dict[tuple[int, int], list[cp_model.IntVar]] = defaultdict(list)
        item_cell_coverers: dict[tuple[int, int, int], list[cp_model.IntVar]] = defaultdict(list)
        star_placers: dict[tuple[int, int, int, int], list[cp_model.IntVar]] = defaultdict(list)
        obj_terms: list[cp_model.LinearExpr] = []

        for i, cands in enumerate(candidates_by_item):
            if not cands:
                continue
            inst_id = owned[i][0]
            prior_pose = prior_by_id.get(inst_id)
            item_vars: list[cp_model.IntVar] = []
            for p_idx, cand in enumerate(cands):
                var = model.new_bool_var(f"x_{i}_{p_idx}")
                x_vars[(i, p_idx)] = var
                item_vars.append(var)
                score_term = cand.static_score
                # Tiny tie-breaker (+0.01) to prefer keeping prior pose when scores tie.
                if prior_pose is not None and (cand.origin, cand.rotation) == prior_pose:
                    score_term += 1
                if score_term != 0:
                    obj_terms.append(score_term * var)
                for cell in cand.cells:
                    cell_coverers[(cell.row, cell.col)].append(var)
                    item_cell_coverers[(i, cell.row, cell.col)].append(var)
                for s_idx, scell in cand.star_landings.items():
                    star_placers[(i, s_idx, scell.row, scell.col)].append(var)
            model.add_at_most_one(item_vars)
            item_placed_exprs[i] = item_vars

        for coverers in cell_coverers.values():
            if len(coverers) > 1:
                model.add_at_most_one(coverers)

        occ_item: dict[tuple[int, int, int], cp_model.IntVar] = {}
        for (j, r, c), coverers in item_cell_coverers.items():
            occ = model.new_bool_var(f"occ_{j}_{r}_{c}")
            model.add(occ == sum(coverers))
            occ_item[(j, r, c)] = occ

        hit_vars: list[cp_model.IntVar] = []
        for (i, s_idx, sr, sc), placers in star_placers.items():
            star = item_defs[i].stars[s_idx]
            bonus_scaled = round(star.bonus * SCALE)
            if bonus_scaled == 0:
                continue
            for j, item_j in enumerate(item_defs):
                if j == i or (j, sr, sc) not in occ_item:
                    continue
                if not _tags_match(star.tag_filter, item_j.tags):
                    continue
                hit = model.new_bool_var(f"hit_{i}_{s_idx}_{sr}_{sc}_{j}")
                model.add(hit <= sum(placers))
                model.add(hit <= occ_item[(j, sr, sc)])
                hit_vars.append(hit)
                obj_terms.append(bonus_scaled * hit)

        # Recipe-adjacency bonus
        craft_vars: list[tuple[int, int, cp_model.IntVar]] = []
        for recipe in catalog.recipes.values():
            ing_a, ing_b = recipe.ingredients
            idx_a = [
                i for i, (_, item_id) in enumerate(owned)
                if item_id == ing_a and candidates_by_item[i]
            ]
            idx_b = [
                i for i, (_, item_id) in enumerate(owned)
                if item_id == ing_b and candidates_by_item[i]
            ]
            if not idx_a or not idx_b:
                continue
            craft_scaled = round(recipe.craft_bonus * SCALE)
            for i in idx_a:
                for j in idx_b:
                    if i == j:
                        continue
                    cvar = model.new_bool_var(f"craft_{recipe.id}_{i}_{j}")
                    model.add(cvar <= sum(item_placed_exprs[i]))
                    model.add(cvar <= sum(item_placed_exprs[j]))
                    if recipe.requires_adjacency:
                        for p_idx, cand in enumerate(candidates_by_item[i]):
                            adj_occ: list[cp_model.IntVar] = []
                            seen_nbrs: set[tuple[int, int]] = set()
                            for cell in cand.cells:
                                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                    nr, nc = cell.row + dr, cell.col + dc
                                    if (nr, nc) not in seen_nbrs and (j, nr, nc) in occ_item:
                                        seen_nbrs.add((nr, nc))
                                        adj_occ.append(occ_item[(j, nr, nc)])
                            if adj_occ:
                                model.add(x_vars[(i, p_idx)] + cvar - 1 <= sum(adj_occ))
                            else:
                                model.add(x_vars[(i, p_idx)] + cvar <= 1)
                    craft_vars.append((i, j, cvar))
                    obj_terms.append(craft_scaled * cvar)

        # Linear stamina overdraft penalty when hero stamina_regen is provided.
        if stamina_regen is not None and stamina_overdraft_penalty > 0.0:
            stamina_terms: list[cp_model.LinearExpr] = []
            max_demand_scaled = 0
            for i, item_def in enumerate(item_defs):
                if i not in item_placed_exprs:
                    continue
                if item_def.stamina_cost > 0.0 and item_def.cooldown > 0.0:
                    rate_scaled = round((item_def.stamina_cost / item_def.cooldown) * SCALE)
                    if rate_scaled > 0:
                        stamina_terms.append(rate_scaled * sum(item_placed_exprs[i]))
                        max_demand_scaled += rate_scaled

            regen_scaled = round(max(0.0, stamina_regen) * SCALE)
            if stamina_terms and max_demand_scaled > regen_scaled:
                overdraft = model.new_int_var(
                    0, max_demand_scaled - regen_scaled, "stamina_overdraft"
                )
                model.add(overdraft >= sum(stamina_terms) - regen_scaled)
                penalty_weight = round(stamina_overdraft_penalty)
                if penalty_weight > 0:
                    obj_terms.append(-penalty_weight * overdraft)

        model.maximize(sum(obj_terms) if obj_terms else 0)

        # Warm-start hint: prefer prior_placements first, then greedy non-overlapping.
        hint_used: set[tuple[int, int]] = set()
        hinted_items: set[int] = set()
        if prior_by_id:
            for i, cands in enumerate(candidates_by_item):
                prior_pose = prior_by_id.get(owned[i][0])
                if prior_pose is None:
                    continue
                for p_idx, cand in enumerate(cands):
                    if (cand.origin, cand.rotation) == prior_pose and all(
                        (c.row, c.col) not in hint_used for c in cand.cells
                    ):
                        model.add_hint(x_vars[(i, p_idx)], 1)
                        for c in cand.cells:
                            hint_used.add((c.row, c.col))
                        hinted_items.add(i)
                        break

        for i, cands in enumerate(candidates_by_item):
            if i in hinted_items:
                continue
            for p_idx, cand in enumerate(cands):
                if all((c.row, c.col) not in hint_used for c in cand.cells):
                    model.add_hint(x_vars[(i, p_idx)], 1)
                    for c in cand.cells:
                        hint_used.add((c.row, c.col))
                    break

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit_s
        solver.parameters.num_search_workers = self.num_search_workers
        solver.parameters.linearization_level = 0
        solver.parameters.cp_model_presolve = False
        status = solver.solve(model)

        placements: list[PlacedItem] = []
        unplaced: list[str] = []
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            for i, (inst_id, item_id) in enumerate(owned):
                placed = False
                for p_idx, cand in enumerate(candidates_by_item[i]):
                    if solver.value(x_vars[(i, p_idx)]) == 1:
                        placements.append(
                            PlacedItem(
                                instance_id=inst_id,
                                item_id=item_id,
                                origin=cand.origin,
                                rotation=cand.rotation,
                            )
                        )
                        placed = True
                        break
                if not placed:
                    unplaced.append(inst_id)
            active_stars = sum(int(solver.value(h)) for h in hit_vars)
            craft_pairs = [
                (owned[i][0], owned[j][0])
                for i, j, cv in craft_vars
                if solver.value(cv) == 1
            ]
            obj_val = solver.objective_value / SCALE
        else:
            unplaced = [inst_id for inst_id, _ in owned]
            active_stars = 0
            craft_pairs = []
            obj_val = 0.0

        return PlacementSolution(
            status=solver.status_name(status),
            objective_value=obj_val,
            placements=placements,
            unplaced_instance_ids=unplaced,
            active_star_hits=active_stars,
            craft_pairs=craft_pairs,
            solve_ms=(time.perf_counter() - t0) * 1000.0,
        )
