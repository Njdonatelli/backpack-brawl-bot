"""OR-Tools CP-SAT backpack placement solver."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from ortools.sat.python import cp_model

from backpack_brawl_bot.models.ability_parser import (
    BagSpec,
    expand_item_types,
    load_official_bag_specs,
)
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
DEFAULT_GRID_ROWS: int = 6
DEFAULT_GRID_COLS: int = 9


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
_BAG_SPEC_SIGNATURE_CACHE: dict[tuple[frozenset[str], float], BagSpec] | None = None
_BAG_SPEC_TAGS_CACHE: dict[frozenset[str], BagSpec] | None = None


def _get_bag_spec_lookups() -> tuple[
    dict[tuple[frozenset[str], float], BagSpec],
    dict[frozenset[str], BagSpec],
]:
    """Build cached lookup tables mapping `(eligible_tags, bonus_value)` -> official `BagSpec` (34 Bags)."""
    global _BAG_SPEC_SIGNATURE_CACHE, _BAG_SPEC_TAGS_CACHE
    if _BAG_SPEC_SIGNATURE_CACHE is None or _BAG_SPEC_TAGS_CACHE is None:
        by_sig: dict[tuple[frozenset[str], float], BagSpec] = {}
        by_tags: dict[frozenset[str], BagSpec] = {}
        for spec in load_official_bag_specs().values():
            if not spec.eligible_tags or spec.bonus_value <= 0.0:
                continue
            tag_key = frozenset(t.lower() for t in spec.eligible_tags)
            by_sig[(tag_key, round(spec.bonus_value, 2))] = spec
            if tag_key not in by_tags or spec.is_starting_hero_bag:
                by_tags[tag_key] = spec
        _BAG_SPEC_SIGNATURE_CACHE = by_sig
        _BAG_SPEC_TAGS_CACHE = by_tags
    return _BAG_SPEC_SIGNATURE_CACHE, _BAG_SPEC_TAGS_CACHE


def _match_official_bag_spec(b_tags: tuple[str, ...], b_val: float) -> BagSpec | None:
    """Resolve a grid cell's `(b_tags, b_val)` entry to its official `BagSpec`, if any."""
    if not b_tags or b_val <= 0.0:
        return None
    by_sig, by_tags = _get_bag_spec_lookups()
    tag_key = frozenset(t.lower() for t in b_tags)
    spec = by_sig.get((tag_key, round(b_val, 2)))
    if spec is not None:
        return spec
    return by_tags.get(tag_key)


def build_grid_bag_bonuses(
    placed_bags: Sequence[PlacedItem],
    catalog: Catalog,
    *,
    rows: int = DEFAULT_GRID_ROWS,
    cols: int = DEFAULT_GRID_COLS,
) -> dict[tuple[int, int], tuple[tuple[str, ...], float]]:
    """Build a cell -> `(bag_bonus_tags, bag_bonus_value)` map across all 34 official Bags.

    Passive-only bags (`medium_bag`, `armor_pack`, `stamina_sack`) carry `0.0` bonus and are
    intentionally omitted from `bag_bonuses`.
    """
    bag_specs = load_official_bag_specs()
    bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] = {}
    for bag in placed_bags:
        idef = catalog.items.get(bag.item_id)
        if idef is None or not idef.is_bag:
            continue
        spec = bag_specs.get(bag.item_id.lower())
        if spec is not None:
            b_tags = spec.eligible_tags
            b_val = spec.bonus_value
        else:
            b_tags = idef.bag_bonus_tags
            b_val = idef.bag_bonus_value
        if b_val <= 0.0 or not b_tags:
            continue
        for cell in bag.occupied_cells(idef):
            if 0 <= cell.row < rows and 0 <= cell.col < cols:
                bonuses[(cell.row, cell.col)] = (b_tags, b_val)
    return bonuses


def _is_speed_only_bag(b_tags: tuple[str, ...]) -> bool:
    """Return True if a special bag's bonus tags represent a speed/haste bag (e.g. Fanny Pack)."""
    low = {t.lower() for t in b_tags}
    return bool(low & {"speed", "haste"}) or _FANNY_PACK_SPEED_TAGS.issubset(low)


@lru_cache(maxsize=4096)
def _expanded_item_match_tags(
    item_id: str,
    item_tags: tuple[str, ...],
    subtypes: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Return canonical lowercase tags + subtypes + transitive parent types + `item_id`."""
    expanded = set(expand_item_types((*item_tags, *subtypes)))
    expanded.update(t.lower() for t in item_tags if t)
    expanded.update(t.lower() for t in subtypes if t)
    if item_id:
        expanded.add(item_id.lower())
    return tuple(sorted(expanded))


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
    item_tags = _expanded_item_match_tags(item_def.id, item_def.tags, item_def.subtypes)

    bag_bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] = {}
    bonus_bits = 0
    id_low = item_def.id.lower()
    tags_low = set(item_tags)
    is_shield_item = "shield" in tags_low or any(
        k in id_low for k in ("shield", "buckler", "aegis", "unbreakable_wall", "thornwall")
    )
    is_mineral_tool_item = any(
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
    ) or bool(tags_low & {"gem", "mineral", "ore", "rock"})
    if bag_bonuses_items:
        for (br, bc), (b_tags, b_val) in bag_bonuses_items:
            if b_val <= 0.0:
                continue
            bag_bonuses[(br, bc)] = (b_tags, b_val)
            bonus_bits |= 1 << (br * cols + bc)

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

                # Unified bag-bonus scoring across all 34 official Bags (22 Starting Hero Bags,
                # 1 Round-8 Unique Bag `retiarius_net`, and 11 Shop Bags; `medium_bag`/`armor_pack`/
                # `stamina_sack` have `b_val == 0.0` and were filtered out above).
                if bonus_bits and (cell_mask & bonus_bits):
                    bag_score = 0.0
                    hero_bag_hits = 0
                    hero_bag_val = 0.0
                    hero_bag_extra = 0.0
                    # Score non-hero special bags once per distinct connected special-bag cluster
                    # touched + straddle bonus (so straddling two separate Fanny Packs earns 2x).
                    special_hits: list[tuple[int, int, tuple[str, ...], float]] = []
                    for cr, cc in abs_cells:
                        bonus_entry = bag_bonuses.get((cr, cc))
                        if bonus_entry is None:
                            continue
                        b_tags, b_val = bonus_entry
                        spec = _match_official_bag_spec(b_tags, b_val)
                        is_hero_zone = (cr == 2 or cr == 3) and (4 <= cc <= 6)
                        is_starting_bag_cell = is_hero_zone or bool(
                            spec is not None and spec.is_starting_hero_bag
                        )
                        shop_cond_match = bool(
                            spec is not None
                            and spec.shop_condition_tags
                            and _tags_match(spec.shop_condition_tags, item_tags)
                        )
                        requires_cd = (
                            spec.requires_cooldown
                            if spec is not None
                            else _is_speed_only_bag(b_tags)
                        )
                        # Cooldownless items get zero activation bonus from cooldown-gated bags
                        # unless they satisfy a shop-entered condition (e.g. Cactus, Starbloom,
                        # Dragonleaf, Light, Oakheart Tree).
                        if item_def.cooldown <= 0.0 and requires_cd and not shop_cond_match:
                            if is_hero_zone:
                                # Still allow Ronan Shields in Warrior Backpack (block triggers Armor).
                                if "cactus" in b_tags and is_shield_item:
                                    hero_bag_hits += 1
                                    hero_bag_val = max(hero_bag_val, b_val)
                                    hero_bag_extra = max(hero_bag_extra, 3.0)
                                continue
                            continue

                        if is_starting_bag_cell and is_hero_zone:
                            hero_bag_hits += 1
                            if _tags_match(b_tags, item_tags):
                                hero_bag_val = max(hero_bag_val, b_val)
                            # Unified shop-condition & targeted Hero Bag priorities across all 19 heroes.
                            if "cactus" in b_tags:
                                if id_low in ("cactus", "cactrio"):
                                    hero_bag_extra = max(hero_bag_extra, 6.0)
                                elif is_shield_item:
                                    hero_bag_extra = max(hero_bag_extra, 3.0)
                            elif (
                                ("mineral" in b_tags or "pickaxe" in b_tags)
                                and is_mineral_tool_item
                            ) or shop_cond_match:
                                hero_bag_extra = max(hero_bag_extra, 3.5)
                            elif (
                                spec is not None
                                and not spec.applies_to_all_items
                                and _tags_match(spec.eligible_tags, item_tags)
                            ):
                                hero_bag_extra = max(hero_bag_extra, min(3.0, spec.bonus_value * 0.5))
                        elif _tags_match(b_tags, item_tags):
                            eff_val = b_val
                            if shop_cond_match:
                                eff_val += 2.0
                            special_hits.append((cr, cc, b_tags, eff_val))

                    if special_hits:
                        # Group special-bag hits by (b_tags, connected component) so separate bags
                        # with identical tags (e.g. two Fanny Packs or Sage's two satchels) stack cleanly.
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
                        bag_score += hero_bag_extra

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


def _star_target_allowed(src_def: ItemDef, tgt_def: ItemDef, tag_filter: tuple[str, ...]) -> bool:
    """Return True if `tgt_def` can legally activate a star of `src_def` with `tag_filter`."""
    if src_def.requires_distinct_star_types and tgt_def.id == src_def.id:
        return False
    tgt_tags = _expanded_item_match_tags(tgt_def.id, tgt_def.tags, tgt_def.subtypes)
    return _tags_match(tag_filter, tgt_tags)


def _star_target_group_key(src_def: ItemDef, tgt_idx: int, tgt_def: ItemDef) -> int | str:
    """Distinct-hit key for `(src, tgt)`: `item_id` for distinct-type stars, else instance `tgt_idx`."""
    if src_def.requires_distinct_star_types:
        return tgt_def.id
    return tgt_idx


def _collect_recipe_pairs(
    owned: list[tuple[str, str]],
    candidates_by_item: list[tuple[_CandidatePlacement, ...]],
    catalog: Catalog,
) -> list[tuple[int, int, int, bool, str]]:
    """Collect craft-adjacency pairs across both 2-ingredient `recipes` and 3+/4+-ing `multi_recipes`."""
    owned_by_id: dict[str, list[int]] = defaultdict(list)
    for i, (_, item_id) in enumerate(owned):
        if candidates_by_item[i]:
            owned_by_id[item_id].append(i)

    recipe_pairs: list[tuple[int, int, int, bool, str]] = []
    seen_edges: set[tuple[int, int]] = set()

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
                edge = (min(i, j), max(i, j))
                if ing_a == ing_b and edge in seen_edges:
                    continue
                seen_edges.add(edge)
                recipe_pairs.append((i, j, craft_scaled, recipe.requires_adjacency, recipe.id))

    # Multi-ingredient recipes (3+, 4+, 5-ingredient): when all required ingredients are owned
    # with exact multiset multiplicity, incentivize placing every ingredient adjacent to the
    # recipe hub (or chained for 5-ing crafts so even 1x1 hubs remain geometrically feasible).
    for m_ings, m_res in getattr(catalog, "multi_recipes", ()):
        if len(m_ings) < 3:
            continue
        req_counts = Counter(m_ings)
        if any(len(owned_by_id.get(ing, ())) < cnt for ing, cnt in req_counts.items()):
            continue
        used_per_id: dict[str, int] = defaultdict(int)
        matched_indices: list[int] = []
        for ing in m_ings:
            pos = used_per_id[ing]
            matched_indices.append(owned_by_id[ing][pos])
            used_per_id[ing] = pos + 1
        k = len(matched_indices)
        # Split multi-recipe craft reward across its (k - 1) spanning-tree adjacency edges.
        pair_bonus = round((15.0 / max(1, k - 1)) * SCALE)
        hub = matched_indices[0]
        for step_idx in range(1, k):
            anchor = hub if step_idx <= 3 else matched_indices[step_idx - 3]
            partner = matched_indices[step_idx]
            if anchor == partner:
                continue
            edge = (min(anchor, partner), max(anchor, partner))
            if edge in seen_edges:
                continue
            seen_edges.add(edge)
            recipe_pairs.append((anchor, partner, pair_bonus, True, f"multi:{m_res}"))

    return recipe_pairs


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
        src_def = item_defs[i]
        stars = src_def.stars
        if not stars or not cand.star_landings:
            continue
        # Count at most 1 hit per distinct target instance (prevents multi-cell double-counting)
        # and at most 1 hit per distinct `item_id` when `requires_distinct_star_types=True`.
        best_by_group: dict[int | str, int] = {}
        for s_idx, scell in cand.star_landings:
            star = stars[s_idx]
            bonus_scaled = round(star.bonus * SCALE)
            if bonus_scaled == 0:
                continue
            tgt = cell_owner.get(scell)
            if tgt is not None and tgt != i and _star_target_allowed(src_def, item_defs[tgt], star.tag_filter):
                gkey = _star_target_group_key(src_def, tgt, item_defs[tgt])
                prev = best_by_group.get(gkey)
                if prev is None or bonus_scaled > prev:
                    best_by_group[gkey] = bonus_scaled
        for bonus_scaled in best_by_group.values():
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
    # Track which target groups each already-placed source `src_i` has already hit (for distinct-target/type caps).
    seen_targets_by_src: dict[int, set[int | str]] = defaultdict(set)
    total_stam = 0

    for i in order:
        cands = candidates_by_item[i]
        item_def = item_defs[i]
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

            # Outgoing stars from i -> already placed items (deduped per distinct target/type)
            if has_occupied and cand.star_landings:
                out_by_grp: dict[int | str, int] = {}
                for s_idx, scell in cand.star_landings:
                    tgt = occupied.get(scell)
                    if tgt is not None:
                        tag_filter, bonus_scaled = star_specs_i[s_idx]
                        if bonus_scaled > 0 and _star_target_allowed(item_def, item_defs[tgt], tag_filter):
                            gkey = _star_target_group_key(item_def, tgt, item_defs[tgt])
                            prev = out_by_grp.get(gkey)
                            if prev is None or bonus_scaled > prev:
                                out_by_grp[gkey] = bonus_scaled
                delta += sum(out_by_grp.values())

            # Incoming stars from already placed items -> i (deduped per source & distinct type)
            if has_active_stars:
                in_by_src: dict[int, int] = {}
                for rc in cand.cells:
                    incoming = active_star_targets.get(rc)
                    if incoming:
                        for src_i, tag_filter, bonus_scaled in incoming:
                            src_def = item_defs[src_i]
                            if not _star_target_allowed(src_def, item_def, tag_filter):
                                continue
                            gkey = _star_target_group_key(src_def, i, item_def)
                            if gkey in seen_targets_by_src[src_i]:
                                continue
                            prev = in_by_src.get(src_i)
                            if prev is None or bonus_scaled > prev:
                                in_by_src[src_i] = bonus_scaled
                delta += sum(in_by_src.values())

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
                for src_i, tag_filter, _ in active_star_targets.get(rc, ()):
                    src_def = item_defs[src_i]
                    if _star_target_allowed(src_def, item_def, tag_filter):
                        seen_targets_by_src[src_i].add(_star_target_group_key(src_def, i, item_def))
            for s_idx, scell in cand.star_landings:
                tag_filter, b_scaled = star_specs_i[s_idx]
                if b_scaled != 0:
                    active_star_targets[scell].append(
                        (i, tag_filter, b_scaled)
                    )
                    tgt = occupied.get(scell)
                    if tgt is not None and tgt != i and _star_target_allowed(item_def, item_defs[tgt], tag_filter):
                        seen_targets_by_src[i].add(_star_target_group_key(item_def, tgt, item_defs[tgt]))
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
        recipe_pairs = _collect_recipe_pairs(owned, candidates_by_item, catalog)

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

        # Precompute eligible recipe pairs (2-ingredient `recipes` + 3+/4+-ingredient `multi_recipes`).
        recipe_pairs = _collect_recipe_pairs(owned, candidates_by_item, catalog)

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
        star_target_items: dict[tuple[int, int], tuple[int, ...]] = {}
        needed_occ: set[tuple[int, int, int]] = set()
        for i, s_idx, sr, sc in star_placers:
            src_def = item_defs[i]
            star = src_def.stars[s_idx]
            if round(star.bonus * SCALE) == 0:
                continue
            m_items = star_target_items.get((i, s_idx))
            if m_items is None:
                m_items = tuple(
                    j
                    for j, item_j in enumerate(item_defs)
                    if j != i and _star_target_allowed(src_def, item_j, star.tag_filter)
                )
                star_target_items[(i, s_idx)] = m_items
            for j in m_items:
                if (j, sr, sc) in item_cell_coverers:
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

        # Hybrid exact star-hit formulation:
        # - Single-cell unique targets (cannot double-count across cells or duplicate item IDs) stay
        #   in a single collapsed `hit` var per `(i, s_idx, sr, sc)` for peak CP-SAT speed.
        # - Multi-cell targets (`len(cells) >= 2` when source has >=2 stars) and duplicate-`item_id`
        #   targets on `requires_distinct_star_types=True` items get per-group `add_at_most_one`
        #   constraints so CP-SAT NEVER double-counts multi-cell hits or duplicate Foods.
        owned_id_counts = Counter(item_def.id for item_def in item_defs)
        hit_vars: list[cp_model.IntVar] = []
        group_hits: dict[tuple[int, int | str], list[cp_model.IntVar]] = defaultdict(list)

        for (i, s_idx, sr, sc), placers in star_placers.items():
            m_items = star_target_items.get((i, s_idx))
            if not m_items:
                continue
            src_def = item_defs[i]
            bonus_scaled = round(src_def.stars[s_idx].bonus * SCALE)
            multi_star_src = len(src_def.stars) >= 2
            placer_expr = placers[0] if len(placers) == 1 else cp_model.LinearExpr.sum(placers)

            collapsed_occ: list[cp_model.IntVar] = []
            tracked_occ_by_group: dict[int | str, list[cp_model.IntVar]] = defaultdict(list)
            for j in m_items:
                occ = occ_item.get((j, sr, sc))
                if occ is None:
                    continue
                tgt_def = item_defs[j]
                needs_cap = multi_star_src and (
                    len(tgt_def.cells) >= 2
                    or (src_def.requires_distinct_star_types and owned_id_counts[tgt_def.id] >= 2)
                )
                if needs_cap:
                    gkey = _star_target_group_key(src_def, j, tgt_def)
                    tracked_occ_by_group[gkey].append(occ)
                else:
                    collapsed_occ.append(occ)

            if collapsed_occ:
                hit = model.new_bool_var("")
                model.add(hit <= placer_expr)
                model.add(
                    hit <= (collapsed_occ[0] if len(collapsed_occ) == 1 else cp_model.LinearExpr.sum(collapsed_occ))
                )
                hit_vars.append(hit)
                obj_vars.append(hit)
                obj_coeffs.append(bonus_scaled)

            for gkey, g_occs in tracked_occ_by_group.items():
                ghit = model.new_bool_var("")
                model.add(ghit <= placer_expr)
                model.add(
                    ghit <= (g_occs[0] if len(g_occs) == 1 else cp_model.LinearExpr.sum(g_occs))
                )
                hit_vars.append(ghit)
                group_hits[(i, gkey)].append(ghit)
                obj_vars.append(ghit)
                obj_coeffs.append(bonus_scaled)

        for gh_list in group_hits.values():
            if len(gh_list) > 1:
                model.add_at_most_one(gh_list)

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
        solver.parameters.num_search_workers = self.num_search_workers
        solver.parameters.linearization_level = 0
        solver.parameters.cp_model_presolve = False
        if self.num_search_workers == 1:
            solver.parameters.random_seed = 0
            if self.time_limit_s <= 0.1:
                # Deterministic cutoff fires before wall-clock jitter on short sim budgets,
                # while never inflating `max_time_in_seconds` above `self.time_limit_s`.
                solver.parameters.max_deterministic_time = max(0.002, self.time_limit_s * 0.2)
                solver.parameters.max_time_in_seconds = self.time_limit_s
            else:
                build_elapsed = time.perf_counter() - t0
                solver.parameters.max_time_in_seconds = min(
                    self.time_limit_s, max(0.05, self.time_limit_s - build_elapsed)
                )
        else:
            solver.parameters.max_time_in_seconds = self.time_limit_s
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
