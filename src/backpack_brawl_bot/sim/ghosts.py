"""Seeded rank-tiered opponent ghost board generator."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    Coord,
    GridState,
    ItemDef,
    PlacedItem,
    rotate_cells,
    unique_rotations,
)

RankTier = Literal["bronze", "silver", "gold", "diamond", "heroic", "legendary"]

RARITY_ORDER: dict[str, int] = {
    "common": 0,
    "uncommon": 1,
    "rare": 2,
    "epic": 3,
    "legendary": 4,
    "mythic": 5,
    "unique": 5,
}


@dataclass(frozen=True)
class RankProfile:
    """Scaling parameters for a single ranked tier."""

    name: str
    base_cells_r1: int
    cells_per_round: float
    rarity_round_offset: int
    synergy_bias: float
    hp_mult: float
    armor_base: float
    armor_per_round: float
    bag_bonus_cells: int
    bag_bonus_value: float
    fill_ratio: float


RANK_PROFILES: dict[str, RankProfile] = {
    "bronze": RankProfile(
        name="bronze",
        base_cells_r1=10,
        cells_per_round=0.8,
        rarity_round_offset=-1,
        synergy_bias=0.15,
        hp_mult=0.85,
        armor_base=0.0,
        armor_per_round=0.5,
        bag_bonus_cells=2,
        bag_bonus_value=1.0,
        fill_ratio=0.55,
    ),
    "silver": RankProfile(
        name="silver",
        base_cells_r1=11,
        cells_per_round=0.95,
        rarity_round_offset=0,
        synergy_bias=0.30,
        hp_mult=0.92,
        armor_base=2.0,
        armor_per_round=0.8,
        bag_bonus_cells=3,
        bag_bonus_value=1.5,
        fill_ratio=0.62,
    ),
    "gold": RankProfile(
        name="gold",
        base_cells_r1=12,
        cells_per_round=1.1,
        rarity_round_offset=0,
        synergy_bias=0.45,
        hp_mult=0.98,
        armor_base=4.0,
        armor_per_round=1.1,
        bag_bonus_cells=4,
        bag_bonus_value=2.0,
        fill_ratio=0.68,
    ),
    "diamond": RankProfile(
        name="diamond",
        base_cells_r1=13,
        cells_per_round=1.25,
        rarity_round_offset=1,
        synergy_bias=0.62,
        hp_mult=1.04,
        armor_base=6.0,
        armor_per_round=1.4,
        bag_bonus_cells=5,
        bag_bonus_value=2.5,
        fill_ratio=0.74,
    ),
    "heroic": RankProfile(
        name="heroic",
        base_cells_r1=14,
        cells_per_round=1.35,
        rarity_round_offset=1,
        synergy_bias=0.78,
        hp_mult=1.08,
        armor_base=8.0,
        armor_per_round=1.7,
        bag_bonus_cells=6,
        bag_bonus_value=3.0,
        fill_ratio=0.78,
    ),
    "legendary": RankProfile(
        name="legendary",
        base_cells_r1=15,
        cells_per_round=1.5,
        rarity_round_offset=2,
        synergy_bias=0.92,
        hp_mult=1.15,
        armor_base=12.0,
        armor_per_round=2.0,
        bag_bonus_cells=8,
        bag_bonus_value=3.5,
        fill_ratio=0.84,
    ),
}


class GhostBoard(BaseModel):
    """Generated opponent ghost board and combat stats."""

    hero_name: str
    rank: str
    round_num: int
    grid: GridState
    max_hp: float
    starting_armor: float
    stamina_regen: float
    unlocked_cells: int
    item_count: int


def get_rank_profile(rank: str) -> RankProfile:
    """Resolve rank string (case-insensitive) to a RankProfile."""
    key = rank.strip().lower()
    if key not in RANK_PROFILES:
        valid = ", ".join(RANK_PROFILES.keys())
        raise ValueError(f"Unknown rank {rank!r}. Expected one of: {valid}")
    return RANK_PROFILES[key]


def _build_centered_mask(rows: int, cols: int, target_cells: int) -> list[list[bool]]:
    """Create a contiguous centered unlocked_mask with `target_cells` True entries."""
    total = rows * cols
    clamped = max(4, min(total, target_cells))
    center_r = (rows - 1) / 2.0
    center_c = (cols - 1) / 2.0
    coords = [(r, c) for r in range(rows) for c in range(cols)]
    coords.sort(key=lambda rc: (abs(rc[0] - center_r) + abs(rc[1] - center_c), abs(rc[0] - center_r), rc[0], rc[1]))
    mask = [[False for _ in range(cols)] for _ in range(rows)]
    for r, c in coords[:clamped]:
        mask[r][c] = True
    return mask


def _rarity_weight(rarity: str, effective_round: int) -> float:
    """Compute selection weight for an item's rarity at `effective_round`."""
    tier = RARITY_ORDER.get(rarity.strip().lower(), 1)
    # Target tier rises smoothly from 0 at r1 to ~4.5 at r18+.
    target_tier = min(4.5, max(0.0, (effective_round - 1) * 0.28))
    dist = abs(tier - target_tier)
    # Prevent high-rarity items from showing up too early.
    if tier >= 3 and effective_round < 4:
        return 0.02
    if tier >= 4 and effective_round < 7:
        return 0.01
    return max(0.05, 1.0 / (1.0 + dist * dist * 1.35))


def _item_stamina_per_sec(item_def: ItemDef) -> float:
    """Estimate stamina/sec demand of an item."""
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


def _find_best_placement(
    item_def: ItemDef,
    mask: list[list[bool]],
    occupied: set[tuple[int, int]],
    bag_bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]],
    rows: int,
    cols: int,
    synergy_bias: float,
    rng: random.Random,
) -> PlacedItem | None:
    """Find a legal placement for `item_def`, preferring bag/center cells by synergy_bias."""
    rots = unique_rotations(item_def.cells, item_def.stars)
    best_cand: tuple[float, PlacedItem] | None = None
    candidates: list[tuple[float, PlacedItem]] = []
    tags_lower = {t.lower() for t in item_def.tags}

    for rot in rots:
        rcells = rotate_cells(item_def.cells, rot)
        if not rcells:
            continue
        max_r = max(c.row for c in rcells)
        max_c = max(c.col for c in rcells)
        for r in range(rows - max_r):
            for c in range(cols - max_c):
                abs_rc = [(r + dc.row, c + dc.col) for dc in rcells]
                if not all(mask[rr][cc] and (rr, cc) not in occupied for rr, cc in abs_rc):
                    continue
                score = 0.0
                for rr, cc in abs_rc:
                    bonus = bag_bonuses.get((rr, cc))
                    if bonus is not None:
                        b_tags, b_val = bonus
                        if not b_tags or any(bt.lower() in tags_lower for bt in b_tags):
                            score += b_val
                    # Slight adjacency bonus to already-occupied cells for tighter packing/stars
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        if (rr + dr, cc + dc) in occupied:
                            score += 0.35
                placed = PlacedItem(
                    instance_id="",
                    item_id=item_def.id,
                    origin=Coord(row=r, col=c),
                    rotation=rot,
                )
                candidates.append((score, placed))
                if best_cand is None or score > best_cand[0]:
                    best_cand = (score, placed)

    if not candidates:
        return None
    if rng.random() < synergy_bias and best_cand is not None:
        return best_cand[1]
    return rng.choice(candidates)[1]


def generate_ghost_board(
    round_num: int,
    rank: str,
    catalog: Catalog,
    *,
    seed: int = 0,
    heroes: dict[str, Any] | None = None,
    hero_name: str | None = None,
    rows: int = 7,
    cols: int = 9,
) -> GhostBoard:
    """Generate a deterministic, rank- and round-scaled opponent ghost board."""
    profile = get_rank_profile(rank)
    clamped_round = max(1, min(25, round_num))
    rng = random.Random(seed)

    # Pick opponent hero
    chosen_hero_obj: Any | None = None
    if heroes:
        if hero_name is not None:
            for k, v in heroes.items():
                if k.lower() == hero_name.lower():
                    chosen_hero_obj = v
                    resolved_hero_name = k
                    break
            else:
                resolved_hero_name = hero_name
        else:
            hero_keys = sorted(heroes.keys())
            resolved_hero_name = rng.choice(hero_keys)
            chosen_hero_obj = heroes[resolved_hero_name]
    else:
        resolved_hero_name = hero_name or "Ronan"

    # Grid size scaling
    target_cells = round(profile.base_cells_r1 + (clamped_round - 1) * profile.cells_per_round)
    mask = _build_centered_mask(rows, cols, target_cells)
    unlocked_coords = [(r, c) for r in range(rows) for c in range(cols) if mask[r][c]]
    unlocked_count = len(unlocked_coords)

    # Bag bonus cells in center of unlocked region
    bag_bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] = {}
    center_r = (rows - 1) / 2.0
    center_c = (cols - 1) / 2.0
    unlocked_by_center = sorted(
        unlocked_coords,
        key=lambda rc: (abs(rc[0] - center_r) + abs(rc[1] - center_c), rc[0], rc[1]),
    )
    bonus_count = min(len(unlocked_by_center), profile.bag_bonus_cells + clamped_round // 4)
    for rc in unlocked_by_center[:bonus_count]:
        bag_bonuses[rc] = ((), profile.bag_bonus_value)

    # Candidate item pool (non-bag items matching Shared or opponent hero)
    hero_lower = resolved_hero_name.lower()
    pool: list[ItemDef] = []
    for item_def in catalog.items.values():
        if item_def.is_bag or not item_def.cells:
            continue
        item_hero = str(getattr(item_def, "hero", "Shared")).strip().lower()
        if item_hero in ("", "shared", "neutral", hero_lower):
            pool.append(item_def)
    if not pool:
        pool = [it for it in catalog.items.values() if not it.is_bag and it.cells]
    pool.sort(key=lambda it: it.id)

    effective_round = max(1, clamped_round + profile.rarity_round_offset)
    base_weights = [
        _rarity_weight(it.rarity, effective_round) * (1.0 + max(0.0, it.base_power) * 0.05)
        for it in pool
    ]

    # Hero base stats
    base_hp = float(getattr(chosen_hero_obj, "health", 100.0)) if chosen_hero_obj is not None else 100.0
    base_armor = float(getattr(chosen_hero_obj, "armor", 10.0)) if chosen_hero_obj is not None else 10.0
    stamina_regen = (
        float(getattr(chosen_hero_obj, "stamina_regen", 1.1))
        if chosen_hero_obj is not None
        else 1.1
    )

    max_hp = round((base_hp + (clamped_round - 1) * 6.0) * profile.hp_mult, 1)
    starting_armor = round(base_armor + profile.armor_base + (clamped_round - 1) * profile.armor_per_round, 1)

    # Fill board up to fill_ratio (ramping up over early rounds to match 10g start)
    early_cap = 0.35 + clamped_round * 0.14
    effective_fill = min(profile.fill_ratio, early_cap)
    target_filled = max(2, int(unlocked_count * effective_fill))
    occupied: set[tuple[int, int]] = set()
    placed_items: list[PlacedItem] = []
    stamina_budget = stamina_regen * 1.25
    stamina_used = 0.0
    weapon_count = 0

    is_weapon_flags = ["weapon" in {t.lower() for t in it.tags} for it in pool]
    stam_rates = [_item_stamina_per_sec(it) for it in pool]
    weapon_indices = [idx for idx, flag in enumerate(is_weapon_flags) if flag]

    max_attempts = max(10, target_filled * 2)
    for attempt in range(max_attempts):
        if len(occupied) >= target_filled or not pool:
            break

        if weapon_count == 0 and weapon_indices:
            w_weights = [base_weights[idx] for idx in weapon_indices]
            chosen_idx = rng.choices(weapon_indices, weights=w_weights, k=1)[0]
        else:
            chosen_idx = rng.choices(range(len(pool)), weights=base_weights, k=1)[0]
            if is_weapon_flags[chosen_idx] and stamina_used + stam_rates[chosen_idx] > stamina_budget:
                continue

        chosen = pool[chosen_idx]
        cand = _find_best_placement(
            chosen,
            mask,
            occupied,
            bag_bonuses,
            rows,
            cols,
            profile.synergy_bias,
            rng,
        )
        if cand is None:
            continue

        inst = PlacedItem(
            instance_id=f"ghost_r{clamped_round}_{attempt}_{chosen.id}",
            item_id=chosen.id,
            origin=cand.origin,
            rotation=cand.rotation,
        )
        placed_items.append(inst)
        for cell in inst.occupied_cells(chosen):
            occupied.add((cell.row, cell.col))
        stamina_used += stam_rates[chosen_idx]
        if is_weapon_flags[chosen_idx]:
            weapon_count += 1

    grid = GridState(
        rows=rows,
        cols=cols,
        unlocked_mask=mask,
        bag_bonuses=bag_bonuses,
        placed_items=placed_items,
        storage_items=[],
    )

    return GhostBoard(
        hero_name=resolved_hero_name,
        rank=profile.name,
        round_num=clamped_round,
        grid=grid,
        max_hp=max_hp,
        starting_armor=starting_armor,
        stamina_regen=stamina_regen,
        unlocked_cells=unlocked_count,
        item_count=len(placed_items),
    )
