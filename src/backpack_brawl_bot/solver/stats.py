"""CP-STAT board telemetry and combat/stamina analytics."""

from __future__ import annotations

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    Coord,
    CPStatReport,
    GridState,
    HeroDef,
    ItemDef,
    PlacedItem,
    PlacementSolution,
)

# 0-stamina raw minerals and snowballs that carry ranged_weapon/damage stats in the catalog
# but are mining materials/throwables rather than real combat weapons (Dorf weapon_count fix).
_RAW_MINERAL_OR_SNOWBALL_IDS: frozenset[str] = frozenset(
    {
        "rock",
        "pebble",
        "lumps_of_coal",
        "coal",
        "iron_ore",
        "adamantite_ore",
        "gold_ore",
        "copper_ore",
        "lava_rock",
        "elementium_ore",
        "snowball",
        "boulder",
        "snow_boulder",
        "lava_boulder",
    }
)


def _is_excluded_from_weapon_count(item_def: ItemDef) -> bool:
    """Exclude 0-stamina bees/flies and raw minerals/snowballs from weapon_count."""
    if item_def.stamina_cost > 0.0:
        return False
    tags = {t.lower() for t in item_def.tags}
    iid = item_def.id.lower()
    if "bee" in tags or "fly" in tags:
        return True
    if iid in _RAW_MINERAL_OR_SNOWBALL_IDS:
        return True
    return (
        "mineral" in tags
        and "ranged_weapon" in tags
        and "golem" not in tags
        and "pet" not in tags
        and (item_def.rarity in ("common", "uncommon", "rare", "special") or iid.endswith(("_ore", "_rock")))
    )


def _tags_match(required: tuple[str, ...], item_tags: tuple[str, ...]) -> bool:
    """Return True if `required` is empty or shares at least one tag with `item_tags`."""
    if not required:
        return True
    return any(tag in item_tags for tag in required)


def _are_adjacent(cells_a: set[Coord], cells_b: set[Coord]) -> bool:
    """Return True if any cell in `cells_a` is orthogonally adjacent to any cell in `cells_b`."""
    for cell in cells_a:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if Coord(row=cell.row + dr, col=cell.col + dc) in cells_b:
                return True
    return False


def compute_board_stats(
    grid: GridState,
    catalog: Catalog,
    hero: HeroDef | None = None,
    solution: PlacementSolution | None = None,
) -> CPStatReport:
    """Compute CP-STAT board utilization, synergy, stamina, and DPS/EHP telemetry."""
    placements: list[PlacedItem] = (
        solution.placements if solution is not None else grid.placed_items
    )
    unlocked_cells = sum(1 for row in grid.unlocked_mask for cell in row if cell)

    occupied_coords: set[Coord] = set()
    cell_owner: dict[Coord, tuple[int, PlacedItem]] = {}
    cells_by_idx: dict[int, set[Coord]] = {}

    weapon_count = 0
    bag_bonus_hits = 0
    stamina_demand = 0.0
    raw_weapon_dps = 0.0
    dot_dps = 0.0
    ehp_per_sec = 0.0
    static_obj = 0.0

    for idx, placed in enumerate(placements):
        if placed.item_id not in catalog.items:
            continue
        item_def = catalog.get_item(placed.item_id)
        occ = placed.occupied_cells(item_def)
        occ_set = set(occ)
        cells_by_idx[idx] = occ_set
        occupied_coords.update(occ_set)
        for coord in occ_set:
            cell_owner[coord] = (idx, placed)

        static_obj += item_def.base_power

        for coord in occ_set:
            bonus_entry = grid.bag_bonuses.get((coord.row, coord.col))
            if bonus_entry is not None:
                b_tags, b_val = bonus_entry
                if _tags_match(b_tags, item_def.tags):
                    bag_bonus_hits += 1
                    static_obj += b_val

        is_weapon = (
            "weapon" in item_def.tags or item_def.damage_max > 0.0
        ) and not _is_excluded_from_weapon_count(item_def)
        if is_weapon:
            weapon_count += 1

        cd = item_def.cooldown if item_def.cooldown > 0.0 else 4.0
        if item_def.stamina_cost > 0.0 and item_def.cooldown > 0.0:
            stamina_demand += item_def.stamina_cost / item_def.cooldown

        avg_dmg = 0.5 * (item_def.damage_min + item_def.damage_max)
        if avg_dmg > 0.0:
            crit_dmg = item_def.crit_damage
            if hero is not None and crit_dmg == 0.5:
                crit_dmg = hero.crit_damage
            crit_mult = 1.0 + item_def.crit_chance * crit_dmg
            raw_weapon_dps += (avg_dmg * item_def.accuracy * crit_mult) / cd

        dot_dps += (
            item_def.poison_apply * 1.0
            + item_def.burn_apply * 1.0
            + item_def.bleed_apply * 0.8
            + item_def.curse_apply * 1.1
            + item_def.thorns_gain * 0.6
        ) / cd

        ehp_per_sec += (
            item_def.armor_gain
            + item_def.heal_amount
            + item_def.lifesteal_gain * 2.0
        ) / cd

    # Star hits (use solution if provided, else compute from placements)
    computed_star_hits = 0
    computed_star_bonus = 0.0
    for idx, placed in enumerate(placements):
        if placed.item_id not in catalog.items:
            continue
        item_def = catalog.get_item(placed.item_id)
        for scoord, star in item_def.stars and placed.star_cells(item_def) or []:
            owner = cell_owner.get(scoord)
            if owner is None:
                continue
            other_idx, other_placed = owner
            if other_idx == idx or other_placed.item_id not in catalog.items:
                continue
            other_def = catalog.get_item(other_placed.item_id)
            if _tags_match(star.tag_filter, other_def.tags):
                computed_star_hits += 1
                computed_star_bonus += star.bonus

    active_star_hits = (
        solution.active_star_hits if solution is not None else computed_star_hits
    )

    # Craft pairs (use solution if provided, else compute from placements)
    if solution is not None:
        craft_pair_count = len(solution.craft_pairs)
        computed_craft_bonus = 0.0
    else:
        craft_pair_count = 0
        computed_craft_bonus = 0.0
        for recipe in catalog.recipes.values():
            ing_a, ing_b = recipe.ingredients
            idx_a = [
                i for i, p in enumerate(placements)
                if p.item_id == ing_a and i in cells_by_idx
            ]
            idx_b = [
                i for i, p in enumerate(placements)
                if p.item_id == ing_b and i in cells_by_idx
            ]
            for i in idx_a:
                for j in idx_b:
                    if i == j:
                        continue
                    if not recipe.requires_adjacency or _are_adjacent(
                        cells_by_idx[i], cells_by_idx[j]
                    ):
                        craft_pair_count += 1
                        computed_craft_bonus += recipe.craft_bonus

    stamina_regen = hero.stamina_regen if hero is not None else 1.0
    stamina_utilization = (
        stamina_demand / stamina_regen if stamina_regen > 0.0 else 0.0
    )
    stamina_starved = stamina_demand > stamina_regen

    # Starved weapons fire proportionally slower in combat.
    stamina_scale = (
        min(1.0, stamina_regen / stamina_demand) if stamina_demand > 0.0 else 1.0
    )
    # Star hits provide ~8% effective DPS boost per hit.
    star_mult = 1.0 + 0.08 * active_star_hits
    estimated_dps = (raw_weapon_dps * stamina_scale + dot_dps) * star_mult

    occupied_cells = len(occupied_coords)
    cell_utilization = (
        occupied_cells / unlocked_cells if unlocked_cells > 0 else 0.0
    )
    objective_value = (
        solution.objective_value
        if solution is not None
        else (static_obj + computed_star_bonus + computed_craft_bonus)
    )
    solve_ms = solution.solve_ms if solution is not None else 0.0

    return CPStatReport(
        placed_count=len(placements),
        occupied_cells=occupied_cells,
        unlocked_cells=unlocked_cells,
        cell_utilization=round(cell_utilization, 4),
        weapon_count=weapon_count,
        bag_bonus_hits=bag_bonus_hits,
        active_star_hits=active_star_hits,
        craft_pair_count=craft_pair_count,
        stamina_demand_per_sec=round(stamina_demand, 4),
        stamina_regen_per_sec=round(stamina_regen, 4),
        stamina_utilization=round(stamina_utilization, 4),
        stamina_starved=stamina_starved,
        estimated_dps=round(estimated_dps, 4),
        estimated_ehp_per_sec=round(ehp_per_sec, 4),
        objective_value=round(objective_value, 4),
        solve_ms=round(solve_ms, 4),
    )
