"""OR-Tools CP-SAT backpack placement solver."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from ortools.sat.python import cp_model

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    Coord,
    GridState,
    ItemDef,
    PlacedItem,
    PlacementSolution,
    Rotation,
    StarOffset,
    rotate_cells,
    rotate_stars,
    unique_rotations,
)

SCALE: int = 100


@dataclass(frozen=True, slots=True)
class _CandidatePlacement:
    """Precomputed legal placement for an item instance using fast (row, col) tuples."""

    origin: tuple[int, int]
    rotation: Rotation
    cells: tuple[tuple[int, int], ...]
    cell_mask: int
    star_landings: tuple[tuple[int, tuple[int, int]], ...]
    static_score: int


_FANNY_PACK_SPEED_TAGS: frozenset[str] = frozenset(
    {"weapon", "accessory", "armor", "food", "pet", "potion", "tool"}
)


def _is_speed_only_bag(b_tags: tuple[str, ...]) -> bool:
    """Return True if a special bag's bonus tags represent a speed/haste bag (e.g. Fanny Pack)."""
    low = {t.lower() for t in b_tags}
    return bool(low & {"speed", "haste"}) or _FANNY_PACK_SPEED_TAGS.issubset(low)


@lru_cache(maxsize=4096)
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


@lru_cache(maxsize=2048)
def _precomputed_item_geometry(
    cells: tuple[Coord, ...],
    stars: tuple[StarOffset, ...],
    cols: int,
) -> tuple[
    tuple[
        Rotation,
        tuple[tuple[int, int], ...],
        int,
        int,
        int,
        int,
        tuple[tuple[int, int, int], ...],
    ],
    ...,
]:
    """Precompute per-rotation cell offsets, base bitmask, bounds, and star offsets once per item."""
    out: list[
        tuple[
            Rotation,
            tuple[tuple[int, int], ...],
            int,
            int,
            int,
            int,
            tuple[tuple[int, int, int], ...],
        ]
    ] = []
    for rot in unique_rotations(cells, stars):
        rcells = rotate_cells(cells, rot)
        if not rcells:
            continue
        rcells_rc = tuple((dc.row, dc.col) for dc in rcells)
        base_mask = 0
        max_r = 0
        max_c = 0
        for dr, dc in rcells_rc:
            base_mask |= 1 << (dr * cols + dc)
            max_r = max(max_r, dr)
            max_c = max(max_c, dc)
        rstars = rotate_stars(cells, stars, rot) if stars else ()
        rstars_idx_rc = tuple((s_idx, s.row, s.col) for s_idx, s in enumerate(rstars))
        out.append((rot, rcells_rc, len(rcells_rc), base_mask, max_r, max_c, rstars_idx_rc))
    return tuple(out)


def _unlocked_grid_summary(
    unlocked_mask: list[list[bool]],
    rows: int,
    cols: int,
) -> tuple[int, int, int, int, int]:
    """Pack `unlocked_mask` into a single bitmask + tight `(min_r, max_r, min_c, max_c)` bbox."""
    unlocked_bits = 0
    min_ur = rows
    max_ur = -1
    min_uc = cols
    max_uc = -1
    for rr in range(rows):
        row_mask = unlocked_mask[rr]
        row_shift = rr * cols
        for cc in range(cols):
            if row_mask[cc]:
                unlocked_bits |= 1 << (row_shift + cc)
                min_ur = min(min_ur, rr)
                max_ur = max(max_ur, rr)
                min_uc = min(min_uc, cc)
                max_uc = max(max_uc, cc)
    return unlocked_bits, min_ur, max_ur, min_uc, max_uc


@lru_cache(maxsize=8192)
def _generate_candidates_cached(
    item_def: ItemDef,
    rows: int,
    cols: int,
    unlocked_bits: int,
    min_ur: int,
    max_ur: int,
    min_uc: int,
    max_uc: int,
    bag_bonuses_items: tuple[tuple[tuple[int, int], tuple[tuple[str, ...], float]], ...],
) -> tuple[_CandidatePlacement, ...]:
    """Generate and cache all legal placements for `(item_def, unlocked_bits, bag_bonuses)`."""
    if max_ur < 0 or unlocked_bits == 0:
        return ()
    candidates: list[_CandidatePlacement] = []
    geom = _precomputed_item_geometry(item_def.cells, item_def.stars, cols)
    base_power = _effective_base_power(item_def)
    base_static_score = round(base_power * SCALE)
    item_tags = item_def.tags

    bag_bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] = {}
    bonus_bits = 0
    ronan_hero_bag_extra = 0.0
    dorf_hero_bag_extra = 0.0
    if bag_bonuses_items:
        bag_bonuses = dict(bag_bonuses_items)
        for (br, bc), _ in bag_bonuses_items:
            bonus_bits |= 1 << (br * cols + bc)
        id_low = item_def.id.lower()
        tags_low = {t.lower() for t in item_tags}
        if id_low in ("cactus", "cactrio"):
            ronan_hero_bag_extra = 6.0
        elif "shield" in tags_low or any(
            k in id_low for k in ("shield", "buckler", "aegis", "unbreakable_wall", "thornwall")
        ):
            ronan_hero_bag_extra = 3.0
        if any(
            k in id_low
            for k in (
                "ore",
                "coal",
                "ruby",
                "emerald",
                "sapphire",
                "amethyst",
                "diamond",
                "crystal",
                "lava_rock",
                "quartz_sprite",
                "pickaxe",
                "mining_pick",
                "warpick",
                "forge_hammer",
            )
        ) or bool(tags_low & {"gem", "mineral", "ore", "rock"}):
            dorf_hero_bag_extra = 3.5

    for rot, rcells_rc, n_cells, base_mask, max_r, max_c, rstars_idx_rc in geom:
        r_hi = min(rows - max_r, max_ur - max_r + 1)
        c_hi = min(cols - max_c, max_uc - max_c + 1)
        if r_hi <= min_ur or c_hi <= min_uc:
            continue
        has_stars = bool(rstars_idx_rc)

        for r in range(min_ur, r_hi):
            row_shift = r * cols
            for c in range(min_uc, c_hi):
                cell_mask = base_mask << (row_shift + c)
                if (cell_mask & unlocked_bits) != cell_mask:
                    continue

                abs_cells = tuple((r + dr, c + dc) for dr, dc in rcells_rc)

                if has_stars:
                    star_landings = tuple(
                        (s_idx, (r + sdr, c + sdc))
                        for s_idx, sdr, sdc in rstars_idx_rc
                        if 0 <= r + sdr < rows and 0 <= c + sdc < cols
                    )
                else:
                    star_landings = ()

                # Character-specific Hero Bag rule: perks scale by how many INDIVIDUAL items touch
                # >=1 square inside the Hero Bag (rows 2..3, cols 4..6). Award the Hero Bag bonus
                # ONCE per item (not per cell!) + a straddle bonus when a multi-cell item touches
                # only 1 Hero Bag square so more distinct items can fit around the Hero Bag perimeter.
                if bonus_bits and (cell_mask & bonus_bits):
                    bag_score = 0.0
                    touches_ronan_hero_bag = False
                    touches_dorf_hero_bag = False
                    hero_bag_hits = 0
                    hero_bag_val = 0.0
                    # Score non-hero special bags once per distinct connected special-bag cluster
                    # touched + straddle bonus (so straddling two separate Fanny Packs earns 2x).
                    special_hits: list[tuple[int, int, tuple[str, ...], float]] = []
                    for cr, cc in abs_cells:
                        bonus_entry = bag_bonuses.get((cr, cc))
                        if bonus_entry is not None:
                            b_tags, b_val = bonus_entry
                            if "cactus" in b_tags:
                                touches_ronan_hero_bag = True
                            if "mineral" in b_tags or "pickaxe" in b_tags:
                                touches_dorf_hero_bag = True
                            if (cr == 2 or cr == 3) and (4 <= cc <= 6):
                                hero_bag_hits += 1
                                if _tags_match(b_tags, item_tags):
                                    hero_bag_val = max(hero_bag_val, b_val)
                            elif _tags_match(b_tags, item_tags):
                                # RareCroqs (87tezi7MLpk): speed/haste bags do nothing for cooldownless items.
                                if item_def.cooldown <= 0.0 and _is_speed_only_bag(b_tags):
                                    continue
                                special_hits.append((cr, cc, b_tags, b_val))

                    if special_hits:
                        # Group special-bag hits by (b_tags, connected component) so separate bags
                        # with identical tags (e.g. two Fanny Packs) stack cleanly.
                        cluster_vals: list[float] = []
                        visited_hits: set[int] = set()
                        for h_idx, (hr, hc, h_tags, h_val) in enumerate(special_hits):
                            if h_idx in visited_hits:
                                continue
                            stack = [h_idx]
                            visited_hits.add(h_idx)
                            best_v = h_val
                            while stack:
                                cur_i = stack.pop()
                                cr0, cc0, ct0, cv0 = special_hits[cur_i]
                                best_v = max(best_v, cv0)
                                for n_idx, (nr, nc, nt, _nv) in enumerate(special_hits):
                                    if (
                                        n_idx not in visited_hits
                                        and nt == ct0
                                        and abs(nr - cr0) + abs(nc - cc0) == 1
                                    ):
                                        visited_hits.add(n_idx)
                                        stack.append(n_idx)
                            cluster_vals.append(best_v)
                        bag_score += sum(cluster_vals)
                        if len(cluster_vals) >= 2:
                            bag_score += 1.5 * (len(cluster_vals) - 1)

                    if hero_bag_hits > 0:
                        bag_score += hero_bag_val if hero_bag_val > 0.0 else 1.5
                        if n_cells >= 2 and hero_bag_hits == 1:
                            bag_score += 1.5

                    if touches_ronan_hero_bag and ronan_hero_bag_extra > 0.0:
                        # RareCroqs #1 Ronan rule: keep Cactus/Cactrio in Hero Bag (free Cactus/turn)
                        # and poke Shields into Hero Bag (every block procs Hero Bag Armor).
                        bag_score += ronan_hero_bag_extra
                    elif touches_dorf_hero_bag and dorf_hero_bag_extra > 0.0:
                        bag_score += dorf_hero_bag_extra

                    static_score = round((base_power + bag_score) * SCALE)
                else:
                    static_score = base_static_score

                candidates.append(
                    _CandidatePlacement(
                        origin=(r, c),
                        rotation=rot,
                        cells=abs_cells,
                        cell_mask=cell_mask,
                        star_landings=star_landings,
                        static_score=static_score,
                    )
                )
    return tuple(candidates)


def _generate_candidates(
    item_def: ItemDef,
    grid: GridState,
) -> list[_CandidatePlacement]:
    """Generate all legal placements for `item_def` inside `grid.unlocked_mask`."""
    unlocked_bits, min_ur, max_ur, min_uc, max_uc = _unlocked_grid_summary(
        grid.unlocked_mask, grid.rows, grid.cols
    )
    bonuses_items = tuple(sorted(grid.bag_bonuses.items())) if grid.bag_bonuses else ()
    return list(
        _generate_candidates_cached(
            item_def,
            grid.rows,
            grid.cols,
            unlocked_bits,
            min_ur,
            max_ur,
            min_uc,
            max_uc,
            bonuses_items,
        )
    )


def _generate_candidates_batch(
    item_defs: list[ItemDef],
    grid: GridState,
) -> list[tuple[_CandidatePlacement, ...]]:
    """Generate candidate tuples for all items on `grid`, packing mask/bonuses once per solve."""
    rows, cols = grid.rows, grid.cols
    unlocked_bits, min_ur, max_ur, min_uc, max_uc = _unlocked_grid_summary(
        grid.unlocked_mask, rows, cols
    )
    bonuses_items = tuple(sorted(grid.bag_bonuses.items())) if grid.bag_bonuses else ()
    return [
        _generate_candidates_cached(
            item_def,
            rows,
            cols,
            unlocked_bits,
            min_ur,
            max_ur,
            min_uc,
            max_uc,
            bonuses_items,
        )
        for item_def in item_defs
    ]


def _eval_hint_objective(
    chosen: dict[int, int],
    owned: list[tuple[str, str]],
    item_defs: list[ItemDef],
    candidates_by_item: list[tuple[_CandidatePlacement, ...]],
    recipe_pairs: list[tuple[int, int, int, bool, str]],
    prior_by_id: dict[str, tuple[tuple[int, int], Rotation]],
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
        rc_set = set(cand.cells)
        cells_by_item[i] = rc_set
        for rc in rc_set:
            cell_owner[rc] = i

    active_stars = 0
    for i, p_idx in chosen.items():
        cand = candidates_by_item[i][p_idx]
        stars = item_defs[i].stars
        for s_idx, scell in cand.star_landings:
            star = stars[s_idx]
            bonus_scaled = round(star.bonus * SCALE)
            if bonus_scaled == 0:
                continue
            tgt = cell_owner.get(scell)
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
    candidates_by_item: list[tuple[_CandidatePlacement, ...]],
    recipe_pairs: list[tuple[int, int, int, bool, str]],
    prior_by_id: dict[str, tuple[tuple[int, int], Rotation]],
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
    occ_mask = 0
    cells_by_item: dict[int, set[tuple[int, int]]] = {}
    # Star cells cast by already-placed items: (sr, sc) -> list of (src_i, tag_filter, bonus_scaled)
    active_star_targets: dict[tuple[int, int], list[tuple[int, tuple[str, ...], int]]] = defaultdict(list)
    total_stam = 0

    for i in order:
        cands = candidates_by_item[i]
        item_def = item_defs[i]
        item_tags_i = item_def.tags
        star_specs_i = tuple((s.tag_filter, round(s.bonus * SCALE)) for s in item_def.stars)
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
        has_active_stars = bool(active_star_targets)
        has_occupied = bool(occupied)

        for p_idx, cand in enumerate(cands):
            if occ_mask & cand.cell_mask:
                continue

            delta = cand.static_score - stam_delta_pen
            if prior_pose is not None and (cand.origin, cand.rotation) == prior_pose:
                delta += 1

            # Outgoing stars from i -> already placed items
            if has_occupied and cand.star_landings:
                for s_idx, scell in cand.star_landings:
                    tgt = occupied.get(scell)
                    if tgt is not None:
                        tag_filter, bonus_scaled = star_specs_i[s_idx]
                        if _tags_match(tag_filter, item_defs[tgt].tags):
                            delta += bonus_scaled

            # Incoming stars from already placed items -> i
            if has_active_stars:
                for rc in cand.cells:
                    incoming = active_star_targets.get(rc)
                    if incoming:
                        for _, tag_filter, bonus_scaled in incoming:
                            if _tags_match(tag_filter, item_tags_i):
                                delta += bonus_scaled

            # Craft adjacency with already placed partners
            if item_partners:
                for p_j, c_bonus, req_adj in item_partners:
                    if not req_adj:
                        delta += c_bonus
                    else:
                        set_j = cells_by_item[p_j]
                        if any(
                            (cr + dr, cc + dc) in set_j
                            for cr, cc in cand.cells
                            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        ):
                            delta += c_bonus

            if delta > best_delta:
                best_delta = delta
                best_p = p_idx

        if best_p is not None:
            cand = cands[best_p]
            chosen[i] = best_p
            occ_mask |= cand.cell_mask
            rc_set = set(cand.cells)
            cells_by_item[i] = rc_set
            for rc in rc_set:
                occupied[rc] = i
            for s_idx, scell in cand.star_landings:
                tag_filter, b_scaled = star_specs_i[s_idx]
                if b_scaled != 0:
                    active_star_targets[scell].append(
                        (i, tag_filter, b_scaled)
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
                    rc not in prior_occ for rc in cand.cells
                ):
                    prior_chosen[i] = p_idx
                    prior_occ.update(cand.cells)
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
        candidates_by_item: list[tuple[_CandidatePlacement, ...]] = _generate_candidates_batch(
            item_defs, grid
        )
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

        prior_by_id: dict[str, tuple[tuple[int, int], Rotation]] = (
            {p.instance_id: ((p.origin.row, p.origin.col), p.rotation) for p in prior_placements}
            if prior_placements
            else {}
        )
        owned_by_id: dict[str, list[int]] = defaultdict(list)
        for i, (_, item_id) in enumerate(owned):
            if candidates_by_item[i]:
                owned_by_id[item_id].append(i)
        recipe_pairs: list[tuple[int, int, int, bool, str]] = []
        for recipe in catalog.recipes.values():
            ing_a, ing_b = recipe.ingredients
            idx_a = owned_by_id.get(ing_a)
            if not idx_a:
                continue
            idx_b = owned_by_id.get(ing_b)
            if not idx_b:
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
                        origin=Coord(row=cand.origin[0], col=cand.origin[1]),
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
        candidates_by_item: list[tuple[_CandidatePlacement, ...]] = _generate_candidates_batch(
            item_defs, grid
        )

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

        prior_by_id: dict[str, tuple[tuple[int, int], Rotation]] = (
            {p.instance_id: ((p.origin.row, p.origin.col), p.rotation) for p in prior_placements}
            if prior_placements
            else {}
        )

        model = cp_model.CpModel()
        x_vars: dict[tuple[int, int], cp_model.IntVar] = {}
        item_placed_exprs: dict[int, list[cp_model.IntVar]] = {}
        cell_coverers: dict[tuple[int, int], list[cp_model.IntVar]] = defaultdict(list)
        item_cell_coverers: dict[tuple[int, int, int], list[cp_model.IntVar]] = defaultdict(list)
        star_placers: dict[tuple[int, int, int, int], list[cp_model.IntVar]] = defaultdict(list)
        obj_vars: list[cp_model.IntVar] = []
        obj_coeffs: list[int] = []

        for i, cands in enumerate(candidates_by_item):
            if not cands:
                continue
            inst_id = owned[i][0]
            prior_pose = prior_by_id.get(inst_id)
            item_vars: list[cp_model.IntVar] = []
            for p_idx, cand in enumerate(cands):
                var = model.new_bool_var("")
                x_vars[(i, p_idx)] = var
                item_vars.append(var)
                score_term = cand.static_score
                # Tiny tie-breaker (+0.01) to prefer keeping prior pose when scores tie.
                if prior_pose is not None and (cand.origin, cand.rotation) == prior_pose:
                    score_term += 1
                if score_term != 0:
                    obj_vars.append(var)
                    obj_coeffs.append(score_term)
                for cr, cc in cand.cells:
                    cell_coverers[(cr, cc)].append(var)
                    item_cell_coverers[(i, cr, cc)].append(var)
                for s_idx, (sr, sc) in cand.star_landings:
                    star_placers[(i, s_idx, sr, sc)].append(var)
            model.add_at_most_one(item_vars)
            item_placed_exprs[i] = item_vars

        for coverers in cell_coverers.values():
            if len(coverers) > 1:
                model.add_at_most_one(coverers)

        # Precompute eligible recipe pairs (i, j, craft_scaled, requires_adjacency)
        owned_by_id: dict[str, list[int]] = defaultdict(list)
        for i, (_, item_id) in enumerate(owned):
            if candidates_by_item[i]:
                owned_by_id[item_id].append(i)
        recipe_pairs: list[tuple[int, int, int, bool, str]] = []
        for recipe in catalog.recipes.values():
            ing_a, ing_b = recipe.ingredients
            idx_a = owned_by_id.get(ing_a)
            if not idx_a:
                continue
            idx_b = owned_by_id.get(ing_b)
            if not idx_b:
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
        matching_by_filter: dict[tuple[str, ...], tuple[int, ...]] = {}
        star_target_items: dict[tuple[int, int], tuple[int, ...]] = {}
        needed_occ: set[tuple[int, int, int]] = set()
        for i, s_idx, sr, sc in star_placers:
            star = item_defs[i].stars[s_idx]
            if round(star.bonus * SCALE) == 0:
                continue
            tf = star.tag_filter
            m_items = matching_by_filter.get(tf)
            if m_items is None:
                m_items = tuple(
                    j for j, item_j in enumerate(item_defs) if _tags_match(tf, item_j.tags)
                )
                matching_by_filter[tf] = m_items
            star_target_items[(i, s_idx)] = m_items
            for j in m_items:
                if j != i and (j, sr, sc) in item_cell_coverers:
                    needed_occ.add((j, sr, sc))

        for i, j, _, req_adj, _ in recipe_pairs:
            if not req_adj:
                continue
            for cand in candidates_by_item[i]:
                for cr, cc in cand.cells:
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if (j, nr, nc) in item_cell_coverers:
                            needed_occ.add((j, nr, nc))

        occ_item: dict[tuple[int, int, int], cp_model.IntVar] = {}
        for key in needed_occ:
            coverers = item_cell_coverers[key]
            if len(coverers) == 1:
                occ_item[key] = coverers[0]
            else:
                occ = model.new_bool_var("")
                model.add(occ == cp_model.LinearExpr.sum(coverers))
                occ_item[key] = occ

        # Collapsed star-hit formulation: 1 hit var per (i, s_idx, sr, sc) because at most 1 item can occupy (sr, sc).
        hit_vars: list[cp_model.IntVar] = []
        for (i, s_idx, sr, sc), placers in star_placers.items():
            m_items = star_target_items.get((i, s_idx))
            if not m_items:
                continue
            bonus_scaled = round(item_defs[i].stars[s_idx].bonus * SCALE)
            matching_occ = [
                occ_item[(j, sr, sc)]
                for j in m_items
                if j != i and (j, sr, sc) in occ_item
            ]
            if not matching_occ:
                continue
            hit = model.new_bool_var("")
            model.add(hit <= (placers[0] if len(placers) == 1 else cp_model.LinearExpr.sum(placers)))
            model.add(
                hit <= (matching_occ[0] if len(matching_occ) == 1 else cp_model.LinearExpr.sum(matching_occ))
            )
            hit_vars.append(hit)
            obj_vars.append(hit)
            obj_coeffs.append(bonus_scaled)

        # Recipe-adjacency bonus
        craft_vars: list[tuple[int, int, cp_model.IntVar]] = []
        for i, j, craft_scaled, req_adj, _recipe_id in recipe_pairs:
            cvar = model.new_bool_var("")
            model.add(cvar <= cp_model.LinearExpr.sum(item_placed_exprs[i]))
            model.add(cvar <= cp_model.LinearExpr.sum(item_placed_exprs[j]))
            if req_adj:
                for p_idx, cand in enumerate(candidates_by_item[i]):
                    adj_occ: list[cp_model.IntVar] = []
                    seen_nbrs: set[tuple[int, int]] = set()
                    for cr, cc in cand.cells:
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nr, nc = cr + dr, cc + dc
                            if (nr, nc) not in seen_nbrs and (j, nr, nc) in occ_item:
                                seen_nbrs.add((nr, nc))
                                adj_occ.append(occ_item[(j, nr, nc)])
                    if adj_occ:
                        model.add(x_vars[(i, p_idx)] + cvar - 1 <= cp_model.LinearExpr.sum(adj_occ))
                    else:
                        model.add(x_vars[(i, p_idx)] + cvar <= 1)
            craft_vars.append((i, j, cvar))
            obj_vars.append(cvar)
            obj_coeffs.append(craft_scaled)

        # Linear stamina overdraft penalty when hero stamina_regen is provided.
        if penalty_weight > 0:
            stamina_vars: list[cp_model.IntVar] = []
            stamina_coeffs: list[int] = []
            max_demand_scaled = 0
            for i, rate_scaled in enumerate(item_stamina_rates):
                if rate_scaled > 0 and i in item_placed_exprs:
                    for ivar in item_placed_exprs[i]:
                        stamina_vars.append(ivar)
                        stamina_coeffs.append(rate_scaled)
                    max_demand_scaled += rate_scaled

            if stamina_vars and max_demand_scaled > regen_scaled:
                overdraft = model.new_int_var(
                    0, max_demand_scaled - regen_scaled, "stamina_overdraft"
                )
                model.add(
                    overdraft >= cp_model.LinearExpr.weighted_sum(stamina_vars, stamina_coeffs) - regen_scaled
                )
                obj_vars.append(overdraft)
                obj_coeffs.append(-penalty_weight)

        model.maximize(cp_model.LinearExpr.weighted_sum(obj_vars, obj_coeffs) if obj_vars else 0)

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
                                origin=Coord(row=cand.origin[0], col=cand.origin[1]),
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
                            origin=Coord(row=cand.origin[0], col=cand.origin[1]),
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
