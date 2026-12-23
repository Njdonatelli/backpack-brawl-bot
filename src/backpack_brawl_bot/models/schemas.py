"""Core schemas and geometry helpers for Backpack Brawl Bot."""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Rotation = Literal[0, 90, 180, 270]


class Coord(BaseModel):
    """Immutable, hashable 2D grid coordinate."""

    model_config = ConfigDict(frozen=True)

    row: int
    col: int


class StarOffset(BaseModel):
    """Relative star offset from an item's normalized origin."""

    model_config = ConfigDict(frozen=True)

    row: int
    col: int
    tag_filter: tuple[str, ...] = ()
    bonus: float = 0.0


def _rotate_point_cw(row: int, col: int, steps: int) -> tuple[int, int]:
    """Rotate a (row, col) point 90 degrees clockwise `steps` times."""
    r, c = row, col
    for _ in range(steps % 4):
        r, c = c, -r
    return r, c


def _normalization_shift(cells: tuple[Coord, ...], steps: int) -> tuple[int, int]:
    """Compute the (min_row, min_col) shift after rotating `cells`."""
    if not cells:
        return 0, 0
    rotated = [_rotate_point_cw(c.row, c.col, steps) for c in cells]
    return min(r for r, _ in rotated), min(c for _, c in rotated)


@lru_cache(maxsize=4096)
def rotate_cells(cells: tuple[Coord, ...], rotation: Rotation) -> tuple[Coord, ...]:
    """Rotate item cells 90 deg CW per step, normalized so min row=0 and min col=0."""
    if not cells:
        return ()
    steps = rotation // 90
    min_r, min_c = _normalization_shift(cells, steps)
    return tuple(
        Coord(row=r - min_r, col=c - min_c)
        for r, c in (_rotate_point_cw(cell.row, cell.col, steps) for cell in cells)
    )


@lru_cache(maxsize=4096)
def rotate_stars(
    cells: tuple[Coord, ...],
    stars: tuple[StarOffset, ...],
    rotation: Rotation,
) -> tuple[StarOffset, ...]:
    """Transform star offsets in the exact same coordinate frame as `rotate_cells`."""
    if not stars:
        return ()
    steps = rotation // 90
    min_r, min_c = _normalization_shift(cells, steps)
    result: list[StarOffset] = []
    for star in stars:
        r, c = _rotate_point_cw(star.row, star.col, steps)
        result.append(
            StarOffset(
                row=r - min_r,
                col=c - min_c,
                tag_filter=star.tag_filter,
                bonus=star.bonus,
            )
        )
    return tuple(result)


@lru_cache(maxsize=2048)
def _unique_rotations_cached(
    cells: tuple[Coord, ...],
    stars: tuple[StarOffset, ...],
) -> tuple[Rotation, ...]:
    seen: set[tuple[frozenset[Coord], frozenset[StarOffset]]] = set()
    unique: list[Rotation] = []
    rotations: tuple[Rotation, ...] = (0, 90, 180, 270)
    for rot in rotations:
        rc = frozenset(rotate_cells(cells, rot))
        rs = frozenset(rotate_stars(cells, stars, rot))
        sig = (rc, rs)
        if sig not in seen:
            seen.add(sig)
            unique.append(rot)
    return tuple(unique)


def unique_rotations(
    cells: tuple[Coord, ...],
    stars: tuple[StarOffset, ...],
) -> list[Rotation]:
    """Return the distinct rotations (subset of [0, 90, 180, 270]) for an item."""
    return list(_unique_rotations_cached(tuple(cells), tuple(stars)))


class ItemDef(BaseModel):
    """Static definition of an item or bag."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    cost: int
    sell_value: int
    rarity: str
    tags: tuple[str, ...]
    cells: tuple[Coord, ...]
    stars: tuple[StarOffset, ...] = ()
    base_power: float
    is_bag: bool = False
    bag_bonus_tags: tuple[str, ...] = ()
    bag_bonus_value: float = 0.0
    hero: str = "Shared"
    stamina_cost: float = 0.0
    cooldown: float = 0.0
    damage_min: float = 0.0
    damage_max: float = 0.0
    accuracy: float = 1.0
    crit_chance: float = 0.05
    crit_damage: float = 0.5
    armor_gain: float = 0.0
    thorns_gain: float = 0.0
    heal_amount: float = 0.0
    poison_apply: float = 0.0
    burn_apply: float = 0.0
    curse_apply: float = 0.0
    bleed_apply: float = 0.0
    lifesteal_gain: float = 0.0
    unlock_hero: str = ""
    is_starting_hero_bag: bool = False
    is_round8_unique: bool = False
    subtypes: tuple[str, ...] = ()
    star_target_tags: tuple[str, ...] = ()
    mechanics_produced: tuple[str, ...] = ()
    mechanics_consumed: tuple[str, ...] = ()
    requires_distinct_star_types: bool = False
    requires_empty_star: bool = False


class HeroDef(BaseModel):
    """Static definition of a playable hero."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    owned: bool = True
    rating: int = 0
    level: int = 1
    title: str = ""
    health: float = 100.0
    armor: float = 0.0
    stamina: float = 5.0
    stamina_regen: float = 1.0
    crit_damage: float = 0.5
    start_of_combat_bonus: float = 0.0
    sale_chance: float = 0.10
    lives: int = 5
    xp_bonus: float = 0.0


class CPStatReport(BaseModel):
    """Board telemetry and combat/stamina statistics for CP-STAT."""

    model_config = ConfigDict(frozen=True)

    placed_count: int
    occupied_cells: int
    unlocked_cells: int
    cell_utilization: float
    weapon_count: int
    bag_bonus_hits: int
    active_star_hits: int
    craft_pair_count: int
    stamina_demand_per_sec: float
    stamina_regen_per_sec: float
    stamina_utilization: float
    stamina_starved: bool
    estimated_dps: float
    estimated_ehp_per_sec: float
    objective_value: float
    solve_ms: float


class RecipeDef(BaseModel):
    """Static 2-item crafting recipe definition."""

    model_config = ConfigDict(frozen=True)

    id: str
    ingredients: tuple[str, str]
    result_id: str
    craft_bonus: float = 12.0
    requires_adjacency: bool = True


class PlacedItem(BaseModel):
    """An item instance placed on the board."""

    model_config = ConfigDict(frozen=True)

    instance_id: str
    item_id: str
    origin: Coord
    rotation: Rotation = 0

    def occupied_cells(self, item_def: ItemDef) -> tuple[Coord, ...]:
        """Return absolute board coordinates occupied by this placed item."""
        return tuple(
            Coord(row=self.origin.row + c.row, col=self.origin.col + c.col)
            for c in rotate_cells(item_def.cells, self.rotation)
        )

    def star_cells(self, item_def: ItemDef) -> list[tuple[Coord, StarOffset]]:
        """Return absolute board coordinates and metadata for this item's stars."""
        return [
            (Coord(row=self.origin.row + s.row, col=self.origin.col + s.col), s)
            for s in rotate_stars(item_def.cells, item_def.stars, self.rotation)
        ]


class ShopOffer(BaseModel):
    """A single shop slot offer."""

    model_config = ConfigDict(frozen=True)

    slot_index: int
    item_id: str | None = None
    cost: int | None = None
    on_sale: bool = False
    locked: bool = False
    confidence: float = 0.0
    drag_xy: tuple[int, int] | None = None


class ScreenState(str, Enum):
    """Recognized game screen states."""

    HOME = "HOME"
    HERO_SELECT = "HERO_SELECT"
    SHOP = "SHOP"
    BATTLE = "BATTLE"
    POST_BATTLE = "POST_BATTLE"
    RELIC_SELECT = "RELIC_SELECT"
    MATCH_END = "MATCH_END"
    POPUP = "POPUP"
    UNKNOWN = "UNKNOWN"


class GridState(BaseModel):
    """Current state of the backpack grid and storage."""

    rows: int = 6
    cols: int = 9
    unlocked_mask: list[list[bool]]
    bag_bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] = Field(default_factory=dict)
    placed_items: list[PlacedItem] = Field(default_factory=list)
    storage_items: list[str] = Field(default_factory=list)


class GameState(BaseModel):
    """Full observed game state."""

    screen: ScreenState
    round_num: int | None = None
    gold: int | None = None
    lives: int | None = None
    trophies: int | None = None
    grid: GridState
    shop_offers: list[ShopOffer] = Field(default_factory=list)


class PlacementSolution(BaseModel):
    """Output from the OR-Tools backpack placement solver."""

    status: str
    objective_value: float
    placements: list[PlacedItem]
    unplaced_instance_ids: list[str]
    active_star_hits: int
    craft_pairs: list[tuple[str, str]]
    solve_ms: float


class MoveOp(BaseModel):
    """Executable UI operation produced by the action planner."""

    model_config = ConfigDict(frozen=True)

    kind: Literal[
        "buy",
        "sell",
        "move_to_storage",
        "move_from_storage",
        "move_on_board",
        "reroll",
        "lock",
        "fight",
    ]
    item_id: str | None = None
    src_cell: Coord | None = None
    dst_cell: Coord | None = None
    rotation_steps: int = 0
    slot_index: int | None = None
