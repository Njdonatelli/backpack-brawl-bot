"""Seeded rank-tiered opponent ghost board generator."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    Coord,
    GridState,
    ItemDef,
    PlacedItem,
    Rotation,
    rotate_cells,
    rotate_stars,
    unique_rotations,
)

RankTier = Literal["bronze", "silver", "gold", "diamond", "heroic", "legendary"]
META_RANKS: frozenset[str] = frozenset({"diamond", "heroic", "legendary"})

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
class GhostArchetype:
    """Calibrated high-rank opponent meta archetype."""

    id: str
    name: str
    hero: str
    core_item_ids: tuple[str, ...]
    preferred_tags: tuple[str, ...]
    core_weight_mult: float = 6.0
    tag_weight_mult: float = 2.8
    hero_weight_mult: float = 2.4
    synergy_bonus_mult: float = 1.6


META_ARCHETYPES: tuple[GhostArchetype, ...] = (
    GhostArchetype(
        id="ronan_thorns_shield",
        name="Thorns/Shield Ronan",
        hero="Ronan",
        core_item_ids=(
            "wooden_buckler",
            "spiked_shield",
            "heater_shield",
            "thornwall",
            "spinegrowth_breastplate",
            "leather_armor",
            "chainmail",
            "cactus",
            "prickly_potion",
            "knight_s_razor",
            "champion_s_ripper",
            "bolstered_helmet",
        ),
        preferred_tags=("thorns", "shield", "armor", "ronan"),
    ),
    GhostArchetype(
        id="enoch_curse_scythe_pumpkin",
        name="Curse/Scythe/Pumpkin Enoch",
        hero="Enoch",
        core_item_ids=(
            "simple_sickle",
            "grim_scythe",
            "duskreaver",
            "soulharvester",
            "harvest_skull",
            "harvest_pumpkin",
            "lantern",
            "jack_o_lantern",
            "cat_o_lantern",
            "black_cat",
            "scarecrow",
            "ancient_soul",
            "haunted_bat",
            "all_seeing_bat",
            "graveyard_soil",
            "flying_broomstick",
        ),
        preferred_tags=("enoch", "pumpkin", "curse", "pet", "magic"),
    ),
    GhostArchetype(
        id="buzz_poison_bee",
        name="Poison/Bee Buzz",
        hero="Buzz",
        core_item_ids=(
            "queen_bee",
            "goliathfly",
            "scorpionfly",
            "spiked_whip",
            "bramblebat",
            "stingtrap",
            "thorned_crown",
            "sapphire_morpho",
            "poison_dagger",
            "poison_apple",
            "poison_potion",
            "nightshade",
            "bumble_rat",
        ),
        preferred_tags=("buzz", "bee", "fly", "bramble", "honey", "nature", "pet", "poison"),
    ),
    GhostArchetype(
        id="chana_burn_mana",
        name="Burn/Mana Chana",
        hero="Chana",
        core_item_ids=(
            "cinderstaff",
            "fire_sprite",
            "blazing_rod",
            "hungry_wand",
            "iceburn_scepter",
            "frostbite_wand",
            "frozen_sprite",
            "chillbane",
            "mana_crystal",
            "apprentice_wand",
            "torch",
        ),
        preferred_tags=("chana", "fire", "magic", "potion"),
    ),
    GhostArchetype(
        id="skara_bleed_crit",
        name="Bleed/Crit Skara",
        hero="Skara",
        core_item_ids=(
            "wyrmblood_vial",
            "headliner_s_halberd",
            "triple_flourish_flail",
            "crowdpleaser_s_crusher",
            "titlekeeper_s_trident",
            "drakerider_s_javelin",
            "living_legend_s_longsword",
            "chained_twin_choppers",
            "whetstone",
            "hooked_dagger",
            "stamina_potion",
            "health_potion",
            "lucky_clover",
            "chainmail",
            "leather_armor",
            "banana",
        ),
        preferred_tags=("skara", "melee", "weapon", "armor", "potion", "accessory"),
    ),
)

META_ARCHETYPES_BY_ID: dict[str, GhostArchetype] = {a.id: a for a in META_ARCHETYPES}
META_ARCHETYPES_BY_HERO: dict[str, GhostArchetype] = {a.hero.lower(): a for a in META_ARCHETYPES}


def select_meta_archetype(
    seed: int,
    round_num: int,
    rank: str,
    *,
    hero_name: str | None = None,
    archetype: str | None = None,
) -> GhostArchetype | None:
    """Deterministically pick a meta archetype for Diamond/Heroic/Legendary ranks."""
    if archetype is not None:
        key = archetype.strip().lower()
        if key in META_ARCHETYPES_BY_ID:
            return META_ARCHETYPES_BY_ID[key]
        for arch in META_ARCHETYPES:
            if arch.name.lower() == key:
                return arch
        valid = ", ".join(META_ARCHETYPES_BY_ID.keys())
        raise ValueError(f"Unknown archetype {archetype!r}. Expected one of: {valid}")

    if rank.strip().lower() not in META_RANKS:
        return None

    if hero_name is not None:
        return META_ARCHETYPES_BY_HERO.get(hero_name.strip().lower())

    idx = (seed * 31 + round_num * 7) % len(META_ARCHETYPES)
    return META_ARCHETYPES[idx]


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
    archetype: str | None = None


def load_calibrated_profiles(
    path: Path | None = None,
) -> dict[str, RankProfile]:
    """Load optional calibrated rank-tier profiles from data/mined_ghosts.json."""
    target = path or (Path(__file__).resolve().parents[3] / "data" / "mined_ghosts.json")
    if not target.exists():
        return dict(RANK_PROFILES)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return dict(RANK_PROFILES)
    overrides = payload.get("calibrated_profiles")
    if not isinstance(overrides, dict):
        return dict(RANK_PROFILES)
    merged = dict(RANK_PROFILES)
    for rank_key, fields in overrides.items():
        if rank_key in merged and isinstance(fields, dict):
            base = merged[rank_key]
            merged[rank_key] = replace(
                base,
                base_cells_r1=int(fields.get("base_cells_r1", base.base_cells_r1)),
                cells_per_round=float(fields.get("cells_per_round", base.cells_per_round)),
                fill_ratio=float(fields.get("fill_ratio", base.fill_ratio)),
                hp_mult=float(fields.get("hp_mult", base.hp_mult)),
                synergy_bias=float(fields.get("synergy_bias", base.synergy_bias)),
            )
    return merged


def get_rank_profile(rank: str, calibrated_path: Path | None = None) -> RankProfile:
    """Resolve rank string (case-insensitive) to a RankProfile."""
    key = rank.strip().lower()
    profiles = load_calibrated_profiles(calibrated_path) if calibrated_path is not None else RANK_PROFILES
    if key not in profiles:
        valid = ", ".join(profiles.keys())
        raise ValueError(f"Unknown rank {rank!r}. Expected one of: {valid}")
    return profiles[key]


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
    *,
    placed_cells_tags: dict[tuple[int, int], frozenset[str]] | None = None,
    existing_star_targets: dict[tuple[int, int], list[tuple[tuple[str, ...], float]]] | None = None,
    synergy_mult: float = 1.0,
) -> PlacedItem | None:
    """Find a legal placement for `item_def`, scoring bag bonuses, adjacency, and star webs."""
    rots = unique_rotations(item_def.cells, item_def.stars)
    best_cand: tuple[float, int, int, Rotation] | None = None
    candidates: list[tuple[float, int, int, Rotation]] = []
    tags_lower = frozenset(t.lower() for t in item_def.tags)

    for rot in rots:
        rcells = rotate_cells(item_def.cells, rot)
        if not rcells:
            continue
        rcells_rc = tuple((dc.row, dc.col) for dc in rcells)
        rstars = rotate_stars(item_def.cells, item_def.stars, rot) if item_def.stars else ()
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
                if not ok:
                    continue
                score = 0.0
                for dr, dc in rcells_rc:
                    rr, cc = r + dr, c + dc
                    bonus = bag_bonuses.get((rr, cc))
                    if bonus is not None:
                        b_tags, b_val = bonus
                        if not b_tags or any(bt.lower() in tags_lower for bt in b_tags):
                            score += b_val
                    # Backward star hits: already-placed items pointing stars onto this cell
                    if existing_star_targets:
                        incoming = existing_star_targets.get((rr, cc))
                        if incoming:
                            for s_tags, s_bonus in incoming:
                                if not s_tags or any(st in tags_lower for st in s_tags):
                                    score += s_bonus * synergy_mult
                    # Slight adjacency bonus to already-occupied cells for tighter packing
                    if (rr - 1, cc) in occupied:
                        score += 0.35
                    if (rr + 1, cc) in occupied:
                        score += 0.35
                    if (rr, cc - 1) in occupied:
                        score += 0.35
                    if (rr, cc + 1) in occupied:
                        score += 0.35
                # Forward star hits: this item's stars hitting already-placed items
                if rstars and placed_cells_tags:
                    for star in rstars:
                        target_tags = placed_cells_tags.get((r + star.row, c + star.col))
                        if target_tags is not None and (
                            not star.tag_filter or any(st.lower() in target_tags for st in star.tag_filter)
                        ):
                            score += star.bonus * synergy_mult
                cand_entry: tuple[float, int, int, Rotation] = (score, r, c, rot)
                candidates.append(cand_entry)
                if best_cand is None or score > best_cand[0]:
                    best_cand = cand_entry

    if not candidates:
        return None
    chosen = best_cand if (rng.random() < synergy_bias and best_cand is not None) else rng.choice(candidates)
    _, wr, wc, wrot = chosen
    return PlacedItem(
        instance_id="",
        item_id=item_def.id,
        origin=Coord(row=wr, col=wc),
        rotation=wrot,
    )


# Per-catalog cached non-bag ghost candidate pools: (id(catalog), len(items), hero_lower) ->
# tuple of (ItemDef, item_hero_lower, frozenset_lower_tags), sorted by item.id.
_GHOST_POOL_CACHE: dict[
    tuple[int, int, str],
    tuple[tuple[ItemDef, str, frozenset[str]], ...],
] = {}


def _get_hero_ghost_pool(
    catalog: Catalog,
    hero_lower: str,
) -> tuple[tuple[ItemDef, str, frozenset[str]], ...]:
    cache_key = (id(catalog), len(catalog.items), hero_lower)
    cached = _GHOST_POOL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    entries: list[tuple[ItemDef, str, frozenset[str]]] = []
    for item_def in catalog.items.values():
        if item_def.is_bag or not item_def.cells:
            continue
        item_hero = str(getattr(item_def, "hero", "Shared")).strip().lower()
        if item_hero in ("", "shared", "neutral", hero_lower):
            entries.append((item_def, item_hero, frozenset(t.lower() for t in item_def.tags)))
    if not entries:
        entries = [
            (
                it,
                str(getattr(it, "hero", "Shared")).strip().lower(),
                frozenset(t.lower() for t in it.tags),
            )
            for it in catalog.items.values()
            if not it.is_bag and it.cells
        ]
    entries.sort(key=lambda e: e[0].id)
    result = tuple(entries)
    if len(_GHOST_POOL_CACHE) > 256:
        _GHOST_POOL_CACHE.clear()
    _GHOST_POOL_CACHE[cache_key] = result
    return result


def generate_ghost_board(
    round_num: int,
    rank: str,
    catalog: Catalog,
    *,
    seed: int = 0,
    heroes: dict[str, Any] | None = None,
    hero_name: str | None = None,
    archetype: str | None = None,
    rows: int = 7,
    cols: int = 9,
) -> GhostBoard:
    """Generate a deterministic, rank- and round-scaled opponent ghost board."""
    profile = get_rank_profile(rank)
    clamped_round = max(1, min(25, round_num))
    rng = random.Random(seed)

    # Resolve calibrated meta archetype (auto-selected at Diamond/Heroic/Legendary)
    chosen_archetype = select_meta_archetype(
        seed,
        clamped_round,
        profile.name,
        hero_name=hero_name,
        archetype=archetype,
    )

    # Pick opponent hero (archetype hero takes precedence when hero_name not explicitly forced)
    target_hero = hero_name if hero_name is not None else (
        chosen_archetype.hero if chosen_archetype is not None else None
    )
    chosen_hero_obj: Any | None = None
    if heroes:
        if target_hero is not None:
            for k, v in heroes.items():
                if k.lower() == target_hero.lower():
                    chosen_hero_obj = v
                    resolved_hero_name = k
                    break
            else:
                resolved_hero_name = target_hero
        else:
            hero_keys = sorted(heroes.keys())
            resolved_hero_name = rng.choice(hero_keys)
            chosen_hero_obj = heroes[resolved_hero_name]
    else:
        resolved_hero_name = target_hero or "Ronan"

    # Grid size scaling
    target_cells = round(profile.base_cells_r1 + (clamped_round - 1) * profile.cells_per_round)
    mask = _build_centered_mask(rows, cols, target_cells)
    unlocked_coords = [(r, c) for r in range(rows) for c in range(cols) if mask[r][c]]
    unlocked_count = len(unlocked_coords)

    # Bag bonus cells in center of unlocked region (tagged to archetype when active)
    bag_bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] = {}
    center_r = (rows - 1) / 2.0
    center_c = (cols - 1) / 2.0
    unlocked_by_center = sorted(
        unlocked_coords,
        key=lambda rc: (abs(rc[0] - center_r) + abs(rc[1] - center_c), rc[0], rc[1]),
    )
    bonus_count = min(len(unlocked_by_center), profile.bag_bonus_cells + clamped_round // 4)
    bag_tags = chosen_archetype.preferred_tags if chosen_archetype is not None else ()
    for rc in unlocked_by_center[:bonus_count]:
        bag_bonuses[rc] = (bag_tags, profile.bag_bonus_value)

    # Candidate item pool (non-bag items matching Shared or opponent hero)
    hero_lower = resolved_hero_name.lower()
    pool_entries = _get_hero_ghost_pool(catalog, hero_lower)
    pool: list[ItemDef] = [it for it, _, _ in pool_entries]

    effective_round = max(1, clamped_round + profile.rarity_round_offset)
    core_ids = frozenset(chosen_archetype.core_item_ids) if chosen_archetype is not None else frozenset()
    pref_tags = frozenset(t.lower() for t in chosen_archetype.preferred_tags) if chosen_archetype is not None else frozenset()

    base_weights: list[float] = []
    for it, it_hero, it_tags in pool_entries:
        w = _rarity_weight(it.rarity, effective_round) * (1.0 + max(0.0, it.base_power) * 0.05)
        if chosen_archetype is not None:
            if it.id in core_ids:
                w *= chosen_archetype.core_weight_mult
            elif pref_tags and (it_tags & pref_tags):
                w *= chosen_archetype.tag_weight_mult
            if it_hero == hero_lower:
                w *= chosen_archetype.hero_weight_mult
        base_weights.append(w)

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
    placed_cells_tags: dict[tuple[int, int], frozenset[str]] = {}
    existing_star_targets: dict[tuple[int, int], list[tuple[tuple[str, ...], float]]] = {}
    placed_items: list[PlacedItem] = []
    stamina_budget = stamina_regen * 1.25
    stamina_used = 0.0
    weapon_count = 0

    is_weapon_flags = ["weapon" in {t.lower() for t in it.tags} for it in pool]
    stam_rates = [_item_stamina_per_sec(it) for it in pool]
    weapon_indices = [idx for idx, flag in enumerate(is_weapon_flags) if flag]
    synergy_mult = chosen_archetype.synergy_bonus_mult if chosen_archetype is not None else 1.0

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
            placed_cells_tags=placed_cells_tags,
            existing_star_targets=existing_star_targets,
            synergy_mult=synergy_mult,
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
        chosen_tags = frozenset(t.lower() for t in chosen.tags)
        for cell in inst.occupied_cells(chosen):
            rc = (cell.row, cell.col)
            occupied.add(rc)
            placed_cells_tags[rc] = chosen_tags
        for star_coord, star in inst.star_cells(chosen):
            s_rc = (star_coord.row, star_coord.col)
            existing_star_targets.setdefault(s_rc, []).append(
                (tuple(t.lower() for t in star.tag_filter), star.bonus)
            )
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
        archetype=chosen_archetype.id if chosen_archetype is not None else None,
    )
