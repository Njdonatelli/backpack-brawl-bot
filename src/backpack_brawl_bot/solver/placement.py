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
    lower_tags = {t.lower() for t in item_tags}
    return any(tag.lower() in lower_tags for tag in required)


def _effective_base_power(item_def: ItemDef) -> float:
    """Ensure 0-stamina utility items always carry a positive placement incentive."""
    if item_def.stamina_cost <= 0.0:
        return max(item_def.base_power, 0.5)
    return item_def.base_power


def _generate_candidates(
    item_def: ItemDef,
    grid: GridState,
) -> list[_CandidatePlacement]:
    """Generate all legal placements for `item_def` inside `grid.unlocked_mask`."""
    candidates: list[_CandidatePlacement] = []
    rotations = unique_rotations(item_def.cells, item_def.stars)
    base_power = _effective_base_power(item_def)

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
                touches_ronan_hero_bag = False
                for cell in abs_cells:
                    bonus_entry = grid.bag_bonuses.get((cell.row, cell.col))
                    if bonus_entry is not None:
                        b_tags, b_val = bonus_entry
                        if "cactus" in b_tags:
                            touches_ronan_hero_bag = True
                        if _tags_match(b_tags, item_def.tags):
                            bag_score += b_val

                if touches_ronan_hero_bag:
                    # RareCroqs #1 Ronan rule: keep Cactus/Cactrio in Hero Bag (free Cactus/turn)
                    # and poke Shields into Hero Bag (every block procs Hero Bag Armor).
                    id_low = item_def.id.lower()
                    tags_low = {t.lower() for t in item_def.tags}
                    if id_low in ("cactus", "cactrio"):
                        bag_score += 6.0
                    elif "shield" in tags_low or any(
                        k in id_low for k in ("shield", "buckler", "aegis", "unbreakable_wall", "thornwall")
                    ):
                        bag_score += 3.0

                static_score = round((base_power + bag_score) * SCALE)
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


def _eval_hint_objective(
    chosen: dict[int, int],
    owned: list[tuple[str, str]],
    item_defs: list[ItemDef],
    candidates_by_item: list[list[_CandidatePlacement]],
    recipe_pairs: list[tuple[int, int, int, bool, str]],
    prior_by_id: dict[str, tuple[Coord, Rotation]],
    item_stamina_rates: list[int],
    regen_scaled: int,
    penalty_weight: int,
) -> tuple[int, int, list[tuple[str, str]]]:
    """Compute exact CP-SAT objective, active star hits, and craft pairs for a placement dict."""
    cell_owner: dict[tuple[int, int], int] = {}
    cells_by_item: dict[int, set[tuple[int, int]]] = {}
    obj = 0
    total_stam = 0

    for i, p_idx in chosen.items():
        cand = candidates_by_item[i][p_idx]
        obj += cand.static_score
        prior_pose = prior_by_id.get(owned[i][0])
        if prior_pose is not None and (cand.origin, cand.rotation) == prior_pose:
            obj += 1
        total_stam += item_stamina_rates[i]
        rc_set = {(c.row, c.col) for c in cand.cells}
        cells_by_item[i] = rc_set
        for rc in rc_set:
            cell_owner[rc] = i

    active_stars = 0
    for i, p_idx in chosen.items():
        cand = candidates_by_item[i][p_idx]
        stars = item_defs[i].stars
        for s_idx, scell in cand.star_landings.items():
            star = stars[s_idx]
            bonus_scaled = round(star.bonus * SCALE)
            if bonus_scaled == 0:
                continue
            tgt = cell_owner.get((scell.row, scell.col))
            if tgt is not None and tgt != i and _tags_match(star.tag_filter, item_defs[tgt].tags):
                active_stars += 1
                obj += bonus_scaled

    craft_pairs: list[tuple[str, str]] = []
    for i, j, craft_scaled, req_adj, _ in recipe_pairs:
        if i not in cells_by_item or j not in cells_by_item:
            continue
        ok = True
        if req_adj:
            set_j = cells_by_item[j]
            ok = any(
                (r + dr, c + dc) in set_j
                for r, c in cells_by_item[i]
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            )
        if ok:
            obj += craft_scaled
            craft_pairs.append((owned[i][0], owned[j][0]))

    if penalty_weight > 0 and total_stam > regen_scaled:
        obj -= penalty_weight * (total_stam - regen_scaled)

    return obj, active_stars, craft_pairs


def _build_synergy_greedy_hint(
    owned: list[tuple[str, str]],
    item_defs: list[ItemDef],
    candidates_by_item: list[list[_CandidatePlacement]],
    recipe_pairs: list[tuple[int, int, int, bool, str]],
    prior_by_id: dict[str, tuple[Coord, Rotation]],
    item_stamina_rates: list[int],
    regen_scaled: int,
    penalty_weight: int,
) -> tuple[dict[int, int], int, int, list[tuple[str, str]]]:
    """Construct a fast synergy-aware greedy placement to warm-start CP-SAT."""
    # Map recipe partners for fast incremental scoring
    partners_of: dict[int, list[tuple[int, int, bool]]] = defaultdict(list)
    for i, j, craft_scaled, req_adj, _ in recipe_pairs:
        partners_of[i].append((j, craft_scaled, req_adj))
        partners_of[j].append((i, craft_scaled, req_adj))

    # Build item ordering: craft pairs adjacent in order, then star-rich / high-power items
    order: list[int] = []
    seen: set[int] = set()
    for i, j, _, _, _ in sorted(recipe_pairs, key=lambda x: x[2], reverse=True):
        if i not in seen and candidates_by_item[i]:
            order.append(i)
            seen.add(i)
        if j not in seen and candidates_by_item[j]:
            order.append(j)
            seen.add(j)

    remaining = [i for i in range(len(owned)) if i not in seen and candidates_by_item[i]]
    remaining.sort(
        key=lambda i: (
            len(item_defs[i].stars) > 0,
            _effective_base_power(item_defs[i]) + len(item_defs[i].stars) * 1.5,
            len(item_defs[i].cells),
        ),
        reverse=True,
    )
    order.extend(remaining)

    chosen: dict[int, int] = {}
    occupied: dict[tuple[int, int], int] = {}
    cells_by_item: dict[int, set[tuple[int, int]]] = {}
    # Star cells cast by already-placed items: (sr, sc) -> list of (src_i, tag_filter, bonus_scaled)
    active_star_targets: dict[tuple[int, int], list[tuple[int, tuple[str, ...], int]]] = defaultdict(list)
    total_stam = 0

    for i in order:
        cands = candidates_by_item[i]
        item_def = item_defs[i]
        prior_pose = prior_by_id.get(owned[i][0])
        rate_i = item_stamina_rates[i]

        stam_delta_pen = 0
        if penalty_weight > 0 and rate_i > 0:
            old_ov = max(0, total_stam - regen_scaled)
            new_ov = max(0, total_stam + rate_i - regen_scaled)
            stam_delta_pen = penalty_weight * (new_ov - old_ov)

        best_p: int | None = None
        best_delta = 0  # Require strictly positive marginal value (prevents stamina overdraft)

        item_partners = [
            (p_j, c_bonus, req_adj)
            for p_j, c_bonus, req_adj in partners_of.get(i, ())
            if p_j in cells_by_item
        ]

        for p_idx, cand in enumerate(cands):
            if any((c.row, c.col) in occupied for c in cand.cells):
                continue

            delta = cand.static_score - stam_delta_pen
            if prior_pose is not None and (cand.origin, cand.rotation) == prior_pose:
                delta += 1

            # Outgoing stars from i -> already placed items
            for s_idx, scell in cand.star_landings.items():
                tgt = occupied.get((scell.row, scell.col))
                if tgt is not None:
                    star = item_def.stars[s_idx]
                    if _tags_match(star.tag_filter, item_defs[tgt].tags):
                        delta += round(star.bonus * SCALE)

            # Incoming stars from already placed items -> i
            for cell in cand.cells:
                incoming = active_star_targets.get((cell.row, cell.col))
                if incoming:
                    for _, tag_filter, bonus_scaled in incoming:
                        if _tags_match(tag_filter, item_def.tags):
                            delta += bonus_scaled

            # Craft adjacency with already placed partners
            if item_partners:
                for p_j, c_bonus, req_adj in item_partners:
                    if not req_adj:
                        delta += c_bonus
                    else:
                        set_j = cells_by_item[p_j]
                        if any(
                            (cell.row + dr, cell.col + dc) in set_j
                            for cell in cand.cells
                            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        ):
                            delta += c_bonus

            if delta > best_delta:
                best_delta = delta
                best_p = p_idx

        if best_p is not None:
            cand = cands[best_p]
            chosen[i] = best_p
            rc_set = {(c.row, c.col) for c in cand.cells}
            cells_by_item[i] = rc_set
            for rc in rc_set:
                occupied[rc] = i
            for s_idx, scell in cand.star_landings.items():
                star = item_def.stars[s_idx]
                b_scaled = round(star.bonus * SCALE)
                if b_scaled != 0:
                    active_star_targets[(scell.row, scell.col)].append(
                        (i, star.tag_filter, b_scaled)
                    )
            total_stam += rate_i

    best_obj, best_stars, best_crafts = _eval_hint_objective(
        chosen,
        owned,
        item_defs,
        candidates_by_item,
        recipe_pairs,
        prior_by_id,
        item_stamina_rates,
        regen_scaled,
        penalty_weight,
    )

    # Also evaluate prior_placements as a candidate warm-start if provided
    if prior_by_id:
        prior_chosen: dict[int, int] = {}
        prior_occ: set[tuple[int, int]] = set()
        for i, cands in enumerate(candidates_by_item):
            prior_pose = prior_by_id.get(owned[i][0])
            if prior_pose is None:
                continue
            for p_idx, cand in enumerate(cands):
                if (cand.origin, cand.rotation) == prior_pose and all(
                    (c.row, c.col) not in prior_occ for c in cand.cells
                ):
                    prior_chosen[i] = p_idx
                    for c in cand.cells:
                        prior_occ.add((c.row, c.col))
                    break
        if prior_chosen:
            p_obj, p_stars, p_crafts = _eval_hint_objective(
                prior_chosen,
                owned,
                item_defs,
                candidates_by_item,
                recipe_pairs,
                prior_by_id,
                item_stamina_rates,
                regen_scaled,
                penalty_weight,
            )
            if p_obj > best_obj:
                return prior_chosen, p_obj, p_stars, p_crafts

    return chosen, best_obj, best_stars, best_crafts


class PlacementSolver:
    """CP-SAT solver for optimal backpack item placement."""

    def __init__(
        self,
        time_limit_s: float = 1.5,
        num_search_workers: int = 4,
    ) -> None:
        self.time_limit_s = time_limit_s
        self.num_search_workers = num_search_workers

    def solve_greedy(
        self,
        grid: GridState,
        catalog: Catalog,
        extra_items: list[tuple[str, str]] | None = None,
        stamina_regen: float | None = None,
        stamina_overdraft_penalty: float = 18.0,
        prior_placements: list[PlacedItem] | None = None,
    ) -> PlacementSolution:
        """Fast (<2ms) synergy-aware greedy placement using the exact CP-SAT objective."""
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
                status="FEASIBLE",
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
                status="FEASIBLE",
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
        recipe_pairs: list[tuple[int, int, int, bool, str]] = []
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
                    if i != j:
                        recipe_pairs.append((i, j, craft_scaled, recipe.requires_adjacency, recipe.id))

        item_stamina_rates: list[int] = [0] * len(owned)
        regen_scaled = 0
        penalty_weight = 0
        if stamina_regen is not None and stamina_overdraft_penalty > 0.0:
            regen_scaled = round(max(0.0, stamina_regen) * SCALE)
            penalty_weight = round(stamina_overdraft_penalty)
            for i, item_def in enumerate(item_defs):
                if item_def.stamina_cost > 0.0 and item_def.cooldown > 0.0:
                    item_stamina_rates[i] = round(
                        (item_def.stamina_cost / item_def.cooldown) * SCALE
                    )

        hint_chosen, hint_obj, hint_stars, hint_crafts = _build_synergy_greedy_hint(
            owned=owned,
            item_defs=item_defs,
            candidates_by_item=candidates_by_item,
            recipe_pairs=recipe_pairs,
            prior_by_id=prior_by_id,
            item_stamina_rates=item_stamina_rates,
            regen_scaled=regen_scaled,
            penalty_weight=penalty_weight,
        )

        placements: list[PlacedItem] = []
        unplaced: list[str] = []
        for i, (inst_id, item_id) in enumerate(owned):
            p_idx = hint_chosen.get(i)
            if p_idx is not None:
                cand = candidates_by_item[i][p_idx]
                placements.append(
                    PlacedItem(
                        instance_id=inst_id,
                        item_id=item_id,
                        origin=cand.origin,
                        rotation=cand.rotation,
                    )
                )
            else:
                unplaced.append(inst_id)

        return PlacementSolution(
            status="FEASIBLE",
            objective_value=hint_obj / SCALE,
            placements=placements,
            unplaced_instance_ids=unplaced,
            active_star_hits=hint_stars,
            craft_pairs=hint_crafts,
            solve_ms=(time.perf_counter() - t0) * 1000.0,
        )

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

        # Precompute eligible recipe pairs (i, j, craft_scaled, requires_adjacency)
        recipe_pairs: list[tuple[int, int, int, bool, str]] = []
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
                    recipe_pairs.append((i, j, craft_scaled, recipe.requires_adjacency, recipe.id))

        # Precompute per-item stamina rate (scaled)
        item_stamina_rates: list[int] = [0] * len(owned)
        regen_scaled = 0
        penalty_weight = 0
        if stamina_regen is not None and stamina_overdraft_penalty > 0.0:
            regen_scaled = round(max(0.0, stamina_regen) * SCALE)
            penalty_weight = round(stamina_overdraft_penalty)
            for i, item_def in enumerate(item_defs):
                if item_def.stamina_cost > 0.0 and item_def.cooldown > 0.0:
                    item_stamina_rates[i] = round(
                        (item_def.stamina_cost / item_def.cooldown) * SCALE
                    )

        # Build synergy-aware greedy warm-start hint (guarantees CP-SAT >= Greedy)
        hint_chosen, hint_obj, hint_stars, hint_crafts = _build_synergy_greedy_hint(
            owned=owned,
            item_defs=item_defs,
            candidates_by_item=candidates_by_item,
            recipe_pairs=recipe_pairs,
            prior_by_id=prior_by_id,
            item_stamina_rates=item_stamina_rates,
            regen_scaled=regen_scaled,
            penalty_weight=penalty_weight,
        )

        # Determine which (j, r, c) occupancy vars are actually needed by stars or recipes.
        needed_occ: set[tuple[int, int, int]] = set()
        for (i, s_idx, sr, sc) in star_placers:
            star = item_defs[i].stars[s_idx]
            if round(star.bonus * SCALE) == 0:
                continue
            for j, item_j in enumerate(item_defs):
                if j != i and (j, sr, sc) in item_cell_coverers and _tags_match(star.tag_filter, item_j.tags):
                    needed_occ.add((j, sr, sc))

        for i, j, _, req_adj, _ in recipe_pairs:
            if not req_adj:
                continue
            for cand in candidates_by_item[i]:
                for cell in cand.cells:
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cell.row + dr, cell.col + dc
                        if (j, nr, nc) in item_cell_coverers:
                            needed_occ.add((j, nr, nc))

        occ_item: dict[tuple[int, int, int], cp_model.IntVar] = {}
        for key in needed_occ:
            coverers = item_cell_coverers[key]
            if len(coverers) == 1:
                occ_item[key] = coverers[0]
            else:
                j, r, c = key
                occ = model.new_bool_var(f"occ_{j}_{r}_{c}")
                model.add(occ == sum(coverers))
                occ_item[key] = occ

        # Collapsed star-hit formulation: 1 hit var per (i, s_idx, sr, sc) because at most 1 item can occupy (sr, sc).
        hit_vars: list[cp_model.IntVar] = []
        for (i, s_idx, sr, sc), placers in star_placers.items():
            star = item_defs[i].stars[s_idx]
            bonus_scaled = round(star.bonus * SCALE)
            if bonus_scaled == 0:
                continue
            matching_occ = [
                occ_item[(j, sr, sc)]
                for j, item_j in enumerate(item_defs)
                if j != i
                and (j, sr, sc) in occ_item
                and _tags_match(star.tag_filter, item_j.tags)
            ]
            if not matching_occ:
                continue
            hit = model.new_bool_var(f"hit_{i}_{s_idx}_{sr}_{sc}")
            model.add(hit <= (placers[0] if len(placers) == 1 else sum(placers)))
            model.add(hit <= (matching_occ[0] if len(matching_occ) == 1 else sum(matching_occ)))
            hit_vars.append(hit)
            obj_terms.append(bonus_scaled * hit)

        # Recipe-adjacency bonus
        craft_vars: list[tuple[int, int, cp_model.IntVar]] = []
        for i, j, craft_scaled, req_adj, recipe_id in recipe_pairs:
            cvar = model.new_bool_var(f"craft_{recipe_id}_{i}_{j}")
            model.add(cvar <= sum(item_placed_exprs[i]))
            model.add(cvar <= sum(item_placed_exprs[j]))
            if req_adj:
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
        if penalty_weight > 0:
            stamina_terms: list[cp_model.LinearExpr] = []
            max_demand_scaled = 0
            for i, rate_scaled in enumerate(item_stamina_rates):
                if rate_scaled > 0 and i in item_placed_exprs:
                    stamina_terms.append(rate_scaled * sum(item_placed_exprs[i]))
                    max_demand_scaled += rate_scaled

            if stamina_terms and max_demand_scaled > regen_scaled:
                overdraft = model.new_int_var(
                    0, max_demand_scaled - regen_scaled, "stamina_overdraft"
                )
                model.add(overdraft >= sum(stamina_terms) - regen_scaled)
                obj_terms.append(-penalty_weight * overdraft)

        model.maximize(sum(obj_terms) if obj_terms else 0)

        # Apply warm-start hint from synergy-aware greedy heuristic.
        for i, p_idx in hint_chosen.items():
            model.add_hint(x_vars[(i, p_idx)], 1)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit_s
        solver.parameters.num_search_workers = self.num_search_workers
        solver.parameters.linearization_level = 0
        solver.parameters.cp_model_presolve = False
        status = solver.solve(model)

        use_solver = (
            status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
            and round(solver.objective_value) >= hint_obj
        )

        placements: list[PlacedItem] = []
        unplaced: list[str] = []
        if use_solver:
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
            status_name = solver.status_name(status)
        elif hint_chosen:
            for i, (inst_id, item_id) in enumerate(owned):
                p_idx = hint_chosen.get(i)
                if p_idx is not None:
                    cand = candidates_by_item[i][p_idx]
                    placements.append(
                        PlacedItem(
                            instance_id=inst_id,
                            item_id=item_id,
                            origin=cand.origin,
                            rotation=cand.rotation,
                        )
                    )
                else:
                    unplaced.append(inst_id)
            active_stars = hint_stars
            craft_pairs = hint_crafts
            obj_val = hint_obj / SCALE
            status_name = "FEASIBLE"
        else:
            unplaced = [inst_id for inst_id, _ in owned]
            active_stars = 0
            craft_pairs = []
            obj_val = 0.0
            status_name = solver.status_name(status)

        return PlacementSolution(
            status=status_name,
            objective_value=obj_val,
            placements=placements,
            unplaced_instance_ids=unplaced,
            active_star_hits=active_stars,
            craft_pairs=craft_pairs,
            solve_ms=(time.perf_counter() - t0) * 1000.0,
        )
