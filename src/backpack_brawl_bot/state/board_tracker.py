"""Persistent multi-turn board state tracker with vision reconciliation and JSON persistence."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    Coord,
    CPStatReport,
    GameState,
    GridState,
    HeroDef,
    ItemDef,
    PlacedItem,
    PlacementSolution,
    Rotation,
    ScreenState,
    ShopOffer,
    rotate_cells,
)

DEFAULT_ROWS: int = 7
DEFAULT_COLS: int = 9
DEFAULT_STARTING_GOLD: int = 10
DEFAULT_STARTING_LIVES: int = 5
DEFAULT_COOLDOWN_FALLBACK: float = 2.5


class TrackedItem(BaseModel):
    """A persistent item instance tracked across turns on the backpack grid."""

    model_config = ConfigDict(frozen=False)

    instance_id: str
    item_id: str
    origin: Coord
    rotation: Rotation = 0
    acquired_round: int = 1
    source: str = "shop"
    display_name: str | None = None
    category: str | None = None
    stamina_cost: float | None = None
    cooldown: float | None = None
    sell_value: int | None = None
    cells_override: tuple[Coord, ...] | None = None

    def to_placed_item(self) -> PlacedItem:
        """Convert to a solver-compatible `PlacedItem`."""
        return PlacedItem(
            instance_id=self.instance_id,
            item_id=self.item_id,
            origin=self.origin,
            rotation=self.rotation,
        )

    def occupied_cells(self, catalog: Catalog | None = None) -> tuple[Coord, ...]:
        """Return absolute board cells occupied by this tracked item."""
        if catalog is not None:
            item_def = catalog.items.get(self.item_id)
            if item_def is not None:
                orow, ocol = self.origin.row, self.origin.col
                return tuple(
                    Coord(row=orow + c.row, col=ocol + c.col)
                    for c in rotate_cells(item_def.cells, self.rotation)
                )
        if self.cells_override:
            return self.cells_override
        return (self.origin,)

    def is_weapon(self, catalog: Catalog | None = None) -> bool:
        """Return True if this item is a weapon."""
        if self.category is not None:
            return self.category.lower() == "weapon"
        if catalog is not None and self.item_id in catalog.items:
            return "weapon" in catalog.get_item(self.item_id).tags
        return False

    def effective_stamina_cost(self, catalog: Catalog | None = None) -> float:
        """Return stamina cost per activation."""
        if self.stamina_cost is not None:
            return float(self.stamina_cost)
        if catalog is not None and self.item_id in catalog.items:
            item_def = catalog.get_item(self.item_id)
            return float(getattr(item_def, "stamina_cost", 0.0) or 0.0)
        return 0.0

    def effective_cooldown(self, catalog: Catalog | None = None) -> float:
        """Return cooldown in seconds (0.0 if passive/no cooldown)."""
        if self.cooldown is not None:
            return float(self.cooldown)
        if catalog is not None and self.item_id in catalog.items:
            item_def = catalog.get_item(self.item_id)
            return float(getattr(item_def, "cooldown", 0.0) or 0.0)
        return 0.0


class RoundSnapshot(BaseModel):
    """Serializable point-in-time snapshot of a round's board and stats."""

    round_num: int
    hero: str
    trophies: int
    lives: int
    gold: int
    unlocked_cells: int
    placed_count: int
    storage_count: int
    weapon_count: int
    stamina_demand_per_sec: float
    placed_items: list[PlacedItem] = Field(default_factory=list)
    storage_items: list[str] = Field(default_factory=list)
    boons: list[str] = Field(default_factory=list)
    relics: list[str] = Field(default_factory=list)
    won: bool | None = None
    cpstat: dict[str, Any] | None = None


def _empty_mask(rows: int = DEFAULT_ROWS, cols: int = DEFAULT_COLS) -> list[list[bool]]:
    return [[False] * cols for _ in range(rows)]


def _center_4x4_mask(rows: int = DEFAULT_ROWS, cols: int = DEFAULT_COLS) -> list[list[bool]]:
    """Return a 7x9 mask with the central 4x4 region (rows 1..4, cols 3..6) unlocked."""
    mask = _empty_mask(rows, cols)
    r_start = max(0, (rows - 4) // 2)
    c_start = max(0, (cols - 4) // 2 + (1 if cols == 9 else 0))
    for r in range(r_start, min(rows, r_start + 4)):
        for c in range(c_start, min(cols, c_start + 4)):
            mask[r][c] = True
    return mask


# Two sightings in a row before a bag cell is demoted to open floor, so one odd frame
# (a bag mid-drag, a fade) cannot shrink the bag.
OPEN_FLOOR_CONFIRMATIONS = 2


def live_mask_has_center(mask: list[list[bool]]) -> bool:
    """True when any cell in the board centre (rows 1..4, cols 2..6) reads as bag.

    The old check needed (2, 4) itself to be bag. Players move bags, so (2, 4) can be open
    floor; that rejected every live reading and froze the stale starting-bag cells in the
    tracker, and the bot kept dropping items onto open floor.
    """
    for r in range(1, min(5, len(mask))):
        row = mask[r]
        for c in range(2, min(7, len(row))):
            if row[c]:
                return True
    return False


def _cells_are_adjacent(cells_a: Iterable[Coord], cells_b: Iterable[Coord]) -> bool:
    """Return True if any cell in `cells_a` is orthogonally adjacent to any cell in `cells_b`."""
    set_b = set(cells_b)
    for ca in cells_a:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if Coord(row=ca.row + dr, col=ca.col + dc) in set_b:
                return True
    return False


def _find_fit_origin(
    unlocked_mask: list[list[bool]],
    occupied: set[Coord],
    item_def: ItemDef,
    preferred: Iterable[Coord] = (),
) -> tuple[Coord, Rotation] | None:
    """Find a legal (origin, rotation) for `item_def`, trying `preferred` origins first."""
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0
    rotations: tuple[Rotation, ...] = (0, 90, 180, 270)

    def _fits(origin: Coord, rot: Rotation) -> bool:
        cells = PlacedItem(
            instance_id="_fit", item_id=item_def.id, origin=origin, rotation=rot
        ).occupied_cells(item_def)
        return all(
            0 <= cell.row < rows
            and 0 <= cell.col < cols
            and unlocked_mask[cell.row][cell.col]
            and cell not in occupied
            for cell in cells
        )

    for pref in preferred:
        for rot in rotations:
            if _fits(pref, rot):
                return pref, rot

    for r in range(rows):
        for c in range(cols):
            origin = Coord(row=r, col=c)
            for rot in rotations:
                if _fits(origin, rot):
                    return origin, rot
    return None


class PersistentBoardTracker:
    """Tracks multi-turn match state, items, bags, crafts, and vision reconciliation."""

    def __init__(
        self,
        hero: str = "ronan",
        round_num: int = 1,
        trophies: int = 0,
        lives: int = DEFAULT_STARTING_LIVES,
        gold: int = DEFAULT_STARTING_GOLD,
        rows: int = DEFAULT_ROWS,
        cols: int = DEFAULT_COLS,
        unlocked_mask: list[list[bool]] | None = None,
        bag_bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] | None = None,
        placed_items: list[TrackedItem] | None = None,
        storage_items: list[str] | None = None,
        boons: list[str] | None = None,
        relics: list[str] | None = None,
        round_history: list[RoundSnapshot] | None = None,
    ) -> None:
        self.hero: str = hero.lower()
        self.round_num: int = round_num
        self.trophies: int = trophies
        self.lives: int = lives
        self.gold: int = gold
        self.rows: int = rows
        self.cols: int = cols
        self.unlocked_mask: list[list[bool]] = (
            [list(r) for r in unlocked_mask]
            if unlocked_mask is not None
            else _center_4x4_mask(rows, cols)
        )
        self._open_floor_votes: dict[tuple[int, int], int] = {}
        self.bag_bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] = (
            dict(bag_bonuses) if bag_bonuses is not None else {}
        )
        self.placed_items: list[TrackedItem] = list(placed_items) if placed_items else []
        self.storage_items: list[str] = list(storage_items) if storage_items else []
        self.boons: list[str] = list(boons) if boons else []
        self.relics: list[str] = list(relics) if relics else []
        self.round_history: list[RoundSnapshot] = list(round_history) if round_history else []
        self._next_seq: int = len(self.placed_items) + 1

    def _alloc_instance_id(self, item_id: str) -> str:
        existing = {ti.instance_id for ti in self.placed_items}
        while True:
            cand = f"{item_id}_{self._next_seq}"
            self._next_seq += 1
            if cand not in existing:
                return cand

    @classmethod
    def for_hero(
        cls,
        hero: str,
        catalog: Catalog,
        heroes: dict[str, HeroDef] | None = None,
        rows: int = DEFAULT_ROWS,
        cols: int = DEFAULT_COLS,
        live_start: bool = False,
    ) -> PersistentBoardTracker:
        """Initialize a new match tracker with hero-specific starting bag, bonuses, and items."""
        hero_key = hero.strip().lower()
        lives = DEFAULT_STARTING_LIVES
        if heroes:
            hero_def = heroes.get(hero_key) or heroes.get(hero) or heroes.get(hero.title())
            if hero_def is not None:
                lives = int(getattr(hero_def, "lives", DEFAULT_STARTING_LIVES) or DEFAULT_STARTING_LIVES)

        mask = _center_4x4_mask(rows, cols)
        bag_bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] = {}
        starter_specs: list[tuple[tuple[str, ...], Coord]] = []

        if hero_key == "ronan":
            if live_start:
                # Live 6x9 Ronan starts with 10 real cells: 2x2 bag (2..3, 2..3) + 2x3 Champion Bag (2..3, 4..6).
                mask = [[False for _ in range(cols)] for _ in range(rows)]
                for r in (2, 3):
                    for c in (2, 3, 4, 5, 6):
                        if r < rows and c < cols:
                            mask[r][c] = True
                for r in (2, 3):
                    for c in (4, 5, 6):
                        if r < rows and c < cols:
                            bag_bonuses[(r, c)] = (
                                ("weapon", "armor", "shield", "melee", "plant", "cactus"),
                                2.0,
                            )
                starter_specs = [
                    (("training_blade", "dagger", "wooden_sword"), Coord(row=2, col=4)),
                    (("cactus", "wooden_buckler"), Coord(row=3, col=5)),
                ]
            else:
                # Ronan Spiked / Champion Bag on rows 2..3, cols 4..6 (6 cells).
                for r in (2, 3):
                    for c in (4, 5, 6):
                        if r < rows and c < cols:
                            mask[r][c] = True
                            bag_bonuses[(r, c)] = (
                                ("weapon", "armor", "shield", "melee", "plant", "cactus"),
                                2.0,
                            )
                starter_specs = [
                    (("wooden_sword", "knight_sword"), Coord(row=1, col=3)),
                    (("wooden_buckler",), Coord(row=1, col=4)),
                ]
        elif hero_key == "enoch":
            if live_start:
                # Live 6x9 Enoch starts with exactly 10 cells: rows 2..3, cols 2..6.
                mask = [[False for _ in range(cols)] for _ in range(rows)]
                for r in (2, 3):
                    for c in (2, 3, 4, 5, 6):
                        if r < rows and c < cols:
                            mask[r][c] = True
                for r in (2, 3):
                    for c in (4, 5, 6):
                        if r < rows and c < cols:
                            bag_bonuses[(r, c)] = (
                                ("pumpkin", "treat", "candy", "curse", "soul", "food", "nature", "weapon"),
                                2.0,
                            )
                starter_specs = [
                    (("simple_sickle", "wooden_sword"), Coord(row=2, col=3)),
                    (("harvest_pumpkin", "healing_herb"), Coord(row=3, col=4)),
                ]
            else:
                # Enoch Pumpkin Patch bag on rows 2..3, cols 4..5 (2x2).
                for r in (2, 3):
                    for c in (4, 5):
                        if r < rows and c < cols:
                            mask[r][c] = True
                            bag_bonuses[(r, c)] = (
                                ("pumpkin", "treat", "candy", "curse", "soul", "food", "nature", "weapon"),
                                2.0,
                            )
                starter_specs = [
                    (("simple_sickle", "wooden_sword"), Coord(row=1, col=3)),
                    (("harvest_pumpkin", "healing_herb"), Coord(row=2, col=4)),
                ]
        elif hero_key == "dorf":
            if live_start:
                # Live 6x9 Dorf starts with 10 real cells: 2x2 bag (2..3, 2..3) + 2x3 Mining Chest (2..3, 4..6).
                mask = [[False for _ in range(cols)] for _ in range(rows)]
                for r in (2, 3):
                    for c in (2, 3, 4, 5, 6):
                        if r < rows and c < cols:
                            mask[r][c] = True
                for r in (2, 3):
                    for c in (4, 5, 6):
                        if r < rows and c < cols:
                            bag_bonuses[(r, c)] = (
                                ("mineral", "gem", "ore", "coal", "rock", "weapon", "pickaxe", "hammer", "sprite", "craft"),
                                2.5,
                            )
                starter_specs = [
                    (("mining_pick", "rusty_forge_hammer", "wooden_sword"), Coord(row=2, col=4)),
                    (("iron_ore", "lumps_of_coal", "wax_candle"), Coord(row=3, col=5)),
                ]
            else:
                for r in (2, 3):
                    for c in (4, 5, 6):
                        if r < rows and c < cols:
                            mask[r][c] = True
                            bag_bonuses[(r, c)] = (
                                ("mineral", "gem", "ore", "coal", "rock", "weapon", "pickaxe", "hammer", "sprite", "craft"),
                                2.5,
                            )
                starter_specs = [
                    (("mining_pick", "rusty_forge_hammer", "wooden_sword"), Coord(row=1, col=3)),
                    (("iron_ore", "wax_candle"), Coord(row=2, col=4)),
                ]
        elif hero_key == "maximus":
            if live_start:
                # Live 6x9 Maximus starts with 10 real cells: 2x3 Templar's Backpack (2..3, 2..4) + 2x2 Medium Bag (2..3, 5..6).
                mask = [[False for _ in range(cols)] for _ in range(rows)]
                for r in (2, 3):
                    for c in (2, 3, 4, 5, 6):
                        if r < rows and c < cols:
                            mask[r][c] = True
                for r in (2, 3):
                    for c in (2, 3, 4):
                        if r < rows and c < cols:
                            bag_bonuses[(r, c)] = (
                                ("templar", "light", "weapon", "armor", "shield", "accessory", "word"),
                                2.0,
                            )
                starter_specs = [
                    (("spiked_mace", "wooden_sword"), Coord(row=2, col=2)),
                    (("lumen", "healing_herb"), Coord(row=3, col=3)),
                ]
            else:
                for r in (2, 3):
                    for c in (2, 3, 4):
                        if r < rows and c < cols:
                            mask[r][c] = True
                            bag_bonuses[(r, c)] = (
                                ("templar", "light", "weapon", "armor", "shield", "accessory", "word"),
                                2.0,
                            )
                starter_specs = [
                    (("spiked_mace", "wooden_sword"), Coord(row=2, col=2)),
                    (("lumen", "healing_herb"), Coord(row=3, col=3)),
                ]
        else:
            # Default center 4x4 with a modest 2x2 starter bag bonus.
            for r in (2, 3):
                for c in (4, 5):
                    if r < rows and c < cols:
                        bag_bonuses[(r, c)] = ((), 1.0)
            starter_specs = [
                (("wooden_sword", "iron_dagger"), Coord(row=1, col=3)),
                (("healing_herb", "red_apple"), Coord(row=1, col=4)),
            ]

        tracker = cls(
            hero=hero_key,
            round_num=1,
            trophies=0,
            lives=lives,
            gold=DEFAULT_STARTING_GOLD,
            rows=rows,
            cols=cols,
            unlocked_mask=mask,
            bag_bonuses=bag_bonuses,
        )

        occupied: set[Coord] = set()
        for candidate_ids, pref_origin in starter_specs:
            chosen_id = next((cid for cid in candidate_ids if cid in catalog.items), None)
            if chosen_id is None:
                continue
            item_def = catalog.get_item(chosen_id)
            fit = _find_fit_origin(tracker.unlocked_mask, occupied, item_def, preferred=(pref_origin,))
            if fit is None:
                continue
            origin, rot = fit
            ti = TrackedItem(
                instance_id=tracker._alloc_instance_id(chosen_id),
                item_id=chosen_id,
                origin=origin,
                rotation=rot,
                acquired_round=1,
                source="starter",
                display_name=item_def.name,
            )
            tracker.placed_items.append(ti)
            occupied.update(ti.occupied_cells(catalog))

        return tracker

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    def record_bag_expansion(
        self,
        cells: Iterable[Coord],
        bonus_tags: tuple[str, ...] = (),
        bonus_value: float = 0.0,
        cost: int = 0,
    ) -> int:
        """Unlock `cells`, apply optional bag bonuses, and deduct `cost`. Returns newly unlocked count."""
        newly_unlocked = 0
        for cell in cells:
            if 0 <= cell.row < self.rows and 0 <= cell.col < self.cols:
                if not self.unlocked_mask[cell.row][cell.col]:
                    self.unlocked_mask[cell.row][cell.col] = True
                    newly_unlocked += 1
                if bonus_value > 0.0 or bonus_tags:
                    self.bag_bonuses[(cell.row, cell.col)] = (tuple(bonus_tags), float(bonus_value))
        if cost > 0:
            self.gold = max(0, self.gold - cost)
        return newly_unlocked

    def record_buy(
        self,
        item_id: str,
        origin: Coord | None = None,
        rotation: Rotation = 0,
        cost: int | None = None,
        catalog: Catalog | None = None,
        to_storage: bool = False,
        display_name: str | None = None,
        category: str | None = None,
        stamina_cost: float | None = None,
        cooldown: float | None = None,
        sell_value: int | None = None,
        instance_id: str | None = None,
        cells_override: tuple[Coord, ...] | None = None,
    ) -> TrackedItem | None:
        """Record buying an item onto the board or into storage."""
        item_def = catalog.items.get(item_id) if catalog is not None else None
        effective_cost = (
            cost
            if cost is not None
            else (item_def.cost if item_def is not None else 0)
        )
        if effective_cost > 0:
            self.gold = max(0, self.gold - effective_cost)

        if to_storage or origin is None:
            self.storage_items.append(item_id)
            return None

        ti = TrackedItem(
            instance_id=instance_id or self._alloc_instance_id(item_id),
            item_id=item_id,
            origin=origin,
            rotation=rotation,
            acquired_round=self.round_num,
            source="shop",
            display_name=display_name or (item_def.name if item_def is not None else None),
            category=category,
            stamina_cost=stamina_cost,
            cooldown=cooldown,
            sell_value=sell_value,
            cells_override=cells_override,
        )
        self.placed_items.append(ti)
        return ti

    def record_move(
        self,
        instance_id: str,
        dst_origin: Coord,
        dst_rotation: Rotation | None = None,
    ) -> TrackedItem | None:
        """Move an existing placed item to `dst_origin` (and optional `dst_rotation`)."""
        for ti in self.placed_items:
            if ti.instance_id == instance_id:
                ti.origin = dst_origin
                if dst_rotation is not None:
                    ti.rotation = dst_rotation
                ti.cells_override = None
                return ti
        return None

    def apply_solution(self, solution: PlacementSolution, catalog: Catalog | None = None) -> None:
        """Synchronize tracked placed/storage items with an executed CP-SAT `PlacementSolution`."""
        existing_by_id = {ti.instance_id: ti for ti in self.placed_items}
        remaining_storage = list(self.storage_items)
        new_placed: list[TrackedItem] = []

        for p in solution.placements:
            if p.instance_id in existing_by_id:
                ti = existing_by_id[p.instance_id]
                ti.origin = p.origin
                ti.rotation = p.rotation
                ti.cells_override = None
                new_placed.append(ti)
            else:
                if p.item_id in remaining_storage:
                    remaining_storage.remove(p.item_id)
                item_def = catalog.items.get(p.item_id) if catalog is not None else None
                new_placed.append(
                    TrackedItem(
                        instance_id=p.instance_id,
                        item_id=p.item_id,
                        origin=p.origin,
                        rotation=p.rotation,
                        acquired_round=self.round_num,
                        source="storage",
                        display_name=item_def.name if item_def is not None else None,
                    )
                )

        placed_ids = {p.instance_id for p in solution.placements}
        for uid in solution.unplaced_instance_ids:
            if uid in existing_by_id and uid not in placed_ids:
                remaining_storage.append(existing_by_id[uid].item_id)

        self.placed_items = new_placed
        self.storage_items = remaining_storage

    def record_sell(
        self,
        instance_id: str | None = None,
        item_id: str | None = None,
        catalog: Catalog | None = None,
        from_storage: bool = False,
    ) -> int:
        """Sell an item from board or storage, credit gold, and return the sell refund."""
        if not from_storage:
            idx: int | None = None
            for i, ti in enumerate(self.placed_items):
                if instance_id is not None and ti.instance_id == instance_id:
                    idx = i
                    break
                if instance_id is None and item_id is not None and ti.item_id == item_id:
                    idx = i
                    break
            if idx is not None:
                removed = self.placed_items.pop(idx)
                refund = self._compute_sell_value(removed.item_id, removed.sell_value, catalog)
                self.gold += refund
                return refund

        if item_id is not None and item_id in self.storage_items:
            self.storage_items.remove(item_id)
            refund = self._compute_sell_value(item_id, None, catalog)
            self.gold += refund
            return refund
        return 0

    @staticmethod
    def _compute_sell_value(
        item_id: str,
        explicit_sell_value: int | None,
        catalog: Catalog | None,
    ) -> int:
        if explicit_sell_value is not None:
            return max(0, int(explicit_sell_value))
        if catalog is not None and item_id in catalog.items:
            return max(0, int(catalog.get_item(item_id).sell_value))
        return 1

    def record_storage_add(self, item_id: str, instance_id: str | None = None) -> None:
        """Move a placed item into storage (if `instance_id` matches) or append `item_id`."""
        if instance_id is not None:
            for i, ti in enumerate(self.placed_items):
                if ti.instance_id == instance_id:
                    self.placed_items.pop(i)
                    self.storage_items.append(ti.item_id)
                    return
        self.storage_items.append(item_id)

    def record_storage_remove(
        self,
        item_id: str,
        dst_origin: Coord | None = None,
        dst_rotation: Rotation = 0,
        catalog: Catalog | None = None,
    ) -> TrackedItem | None:
        """Remove one `item_id` from storage and optionally place it on the board."""
        if item_id in self.storage_items:
            self.storage_items.remove(item_id)
        if dst_origin is None:
            return None
        item_def = catalog.items.get(item_id) if catalog is not None else None
        ti = TrackedItem(
            instance_id=self._alloc_instance_id(item_id),
            item_id=item_id,
            origin=dst_origin,
            rotation=dst_rotation,
            acquired_round=self.round_num,
            source="storage",
            display_name=item_def.name if item_def is not None else None,
        )
        self.placed_items.append(ti)
        return ti

    def record_boon(self, boon_name: str) -> None:
        """Record an acquired Boon for the current match."""
        cleaned = boon_name.strip()
        if cleaned and cleaned not in self.boons:
            self.boons.append(cleaned)

    def record_relic(self, relic_name: str) -> None:
        """Record an acquired Relic/Unique for the current match."""
        cleaned = relic_name.strip()
        if cleaned and cleaned not in self.relics:
            self.relics.append(cleaned)

    def apply_pending_crafts(self, catalog: Catalog) -> list[tuple[str, str, str]]:
        """Execute all ready crafting recipes on the board. Returns `(ing_a, ing_b, result_id)` list."""
        crafted: list[tuple[str, str, str]] = []
        changed = True
        while changed:
            changed = False
            placed_ids = {ti.item_id for ti in self.placed_items}
            for recipe in catalog.recipes.values():
                ing_a, ing_b = recipe.ingredients
                if ing_a not in placed_ids or ing_b not in placed_ids:
                    continue
                if recipe.result_id not in catalog.items:
                    continue
                pair: tuple[TrackedItem, TrackedItem] | None = None
                for i, ti_a in enumerate(self.placed_items):
                    if ti_a.item_id != ing_a:
                        continue
                    cells_a = ti_a.occupied_cells(catalog)
                    for j, ti_b in enumerate(self.placed_items):
                        if i == j or ti_b.item_id != ing_b:
                            continue
                        if not recipe.requires_adjacency or _cells_are_adjacent(
                            cells_a, ti_b.occupied_cells(catalog)
                        ):
                            pair = (ti_a, ti_b)
                            break
                    if pair is not None:
                        break
                if pair is None:
                    continue

                ti_a, ti_b = pair
                self.placed_items = [
                    ti
                    for ti in self.placed_items
                    if ti.instance_id not in (ti_a.instance_id, ti_b.instance_id)
                ]
                result_def = catalog.get_item(recipe.result_id)
                occupied: set[Coord] = set()
                for ti in self.placed_items:
                    occupied.update(ti.occupied_cells(catalog))
                fit = _find_fit_origin(
                    self.unlocked_mask,
                    occupied,
                    result_def,
                    preferred=(ti_a.origin, ti_b.origin),
                )
                if fit is not None:
                    origin, rot = fit
                    self.placed_items.append(
                        TrackedItem(
                            instance_id=self._alloc_instance_id(recipe.result_id),
                            item_id=recipe.result_id,
                            origin=origin,
                            rotation=rot,
                            acquired_round=self.round_num,
                            source="craft",
                            display_name=result_def.name,
                        )
                    )
                else:
                    self.storage_items.append(recipe.result_id)

                crafted.append((ing_a, ing_b, recipe.result_id))
                changed = True
                break

            if changed:
                continue

            # Also execute 3+-ingredient multi_recipes when all ingredients form a connected adjacent group.
            for ing_tuple, result_id in getattr(catalog, "multi_recipes", ()):
                if len(ing_tuple) < 3 or result_id not in catalog.items:
                    continue
                used_ids: set[str] = set()
                matched_items: list[TrackedItem] = []
                # Greedily select distinct placed items matching each required ingredient (preferring adjacent ones).
                ok = True
                for req_id in ing_tuple:
                    cands = [
                        ti
                        for ti in self.placed_items
                        if ti.item_id == req_id and ti.instance_id not in used_ids
                    ]
                    if not cands:
                        ok = False
                        break
                    if matched_items:
                        group_cells: set[Coord] = set()
                        for m in matched_items:
                            group_cells.update(m.occupied_cells(catalog))
                        adj_cands = [
                            c for c in cands if _cells_are_adjacent(group_cells, c.occupied_cells(catalog))
                        ]
                        if not adj_cands:
                            ok = False
                            break
                        chosen = adj_cands[0]
                    else:
                        chosen = cands[0]
                    used_ids.add(chosen.instance_id)
                    matched_items.append(chosen)
                if not ok:
                    continue

                self.placed_items = [ti for ti in self.placed_items if ti.instance_id not in used_ids]
                result_def = catalog.get_item(result_id)
                occupied_m: set[Coord] = set()
                for ti in self.placed_items:
                    occupied_m.update(ti.occupied_cells(catalog))
                fit = _find_fit_origin(
                    self.unlocked_mask,
                    occupied_m,
                    result_def,
                    preferred=tuple(m.origin for m in matched_items),
                )
                if fit is not None:
                    origin, rot = fit
                    self.placed_items.append(
                        TrackedItem(
                            instance_id=self._alloc_instance_id(result_id),
                            item_id=result_id,
                            origin=origin,
                            rotation=rot,
                            acquired_round=self.round_num,
                            source="craft",
                            display_name=result_def.name,
                        )
                    )
                else:
                    self.storage_items.append(result_id)

                crafted.append((ing_tuple[0], ing_tuple[1], result_id))
                changed = True
                break
        return crafted

    def advance_round(
        self,
        won: bool,
        gold_income: int | None = None,
        catalog: Catalog | None = None,
        cpstat: CPStatReport | dict[str, Any] | None = None,
    ) -> RoundSnapshot:
        """Finalize the current round, log a snapshot, advance round/gold, and apply pending crafts."""
        snap = self.snapshot(cpstat=cpstat, catalog=catalog, won=won)
        self.round_history.append(snap)

        if won:
            self.trophies += 1
        else:
            self.lives = max(0, self.lives - 1)

        self.round_num += 1
        income = gold_income if gold_income is not None else min(15, 7 + self.round_num)
        self.gold += max(0, int(income))

        if catalog is not None:
            self.apply_pending_crafts(catalog)

        return snap

    # ------------------------------------------------------------------
    # Vision reconciliation
    # ------------------------------------------------------------------

    def reconcile_observation(
        self,
        observed_grid: GridState,
        occupied_cells: set[Coord] | None = None,
        round_num: int | None = None,
        gold: int | None = None,
        lives: int | None = None,
        trophies: int | None = None,
        catalog: Catalog | None = None,
        trust_live_mask: bool = False,
        visual_authoritative: bool = False,
        storage_scanned: bool = False,
        open_floor_cells: set[Coord] | None = None,
    ) -> dict[str, int]:
        """Reconcile a live vision observation with persistent multi-turn board state.

        - When `trust_live_mask=True` and the live mask is a clean board reading (`10..48`
          unlocked cells, at least one in the board centre), syncs directly so mid-match resumes
          and bag moves never carry phantom locked cells or miss newly added bags.
        - Otherwise monotonically unions `unlocked_mask` (never shrinks on transient occlusion).
        - `open_floor_cells` (empty cells that positively read as stone floor) demote tracked
          bag cells after `OPEN_FLOOR_CONFIRMATIONS` sightings in a row, so cells a bag left
          stop being placement targets.
        - Preserves tracked items across turns while their cells remain occupied.
        - Removes tracked items whose cells have all cleared.
        - Adds newly recognized items from `observed_grid.placed_items`.
        """
        newly_unlocked = 0
        obs_rows = min(self.rows, len(observed_grid.unlocked_mask))
        obs_cnt = sum(
            1
            for r in range(obs_rows)
            for c in range(min(self.cols, len(observed_grid.unlocked_mask[r])))
            if observed_grid.unlocked_mask[r][c]
        )
        anchor_ok = live_mask_has_center(observed_grid.unlocked_mask)
        if trust_live_mask and 10 <= obs_cnt <= 48 and anchor_ok:
            prev_cnt = self.unlocked_cell_count()
            synced = [[False for _ in range(self.cols)] for _ in range(self.rows)]
            for r in range(obs_rows):
                obs_cols = min(self.cols, len(observed_grid.unlocked_mask[r]))
                for c in range(obs_cols):
                    synced[r][c] = bool(observed_grid.unlocked_mask[r][c])
            self.unlocked_mask = synced
            newly_unlocked = max(0, obs_cnt - prev_cnt)
        else:
            has_existing = any(any(row) for row in self.unlocked_mask)
            cand_new: set[tuple[int, int]] = set()
            for r in range(obs_rows):
                obs_cols = min(self.cols, len(observed_grid.unlocked_mask[r]))
                for c in range(obs_cols):
                    if observed_grid.unlocked_mask[r][c] and not self.unlocked_mask[r][c]:
                        cand_new.add((r, c))

            if cand_new:
                if has_existing:
                    # Anti-poisoning guard: only union cells 8-connected to existing unlocked cells,
                    # and reject dark/transition/tooltip frames that falsely flip >8 cells at once.
                    connected_new: set[tuple[int, int]] = set()
                    frontier = [
                        (r, c)
                        for r in range(self.rows)
                        for c in range(self.cols)
                        if self.unlocked_mask[r][c]
                    ]
                    while frontier:
                        cr, cc = frontier.pop()
                        for dr, dc in (
                            (-1, 0),
                            (1, 0),
                            (0, -1),
                            (0, 1),
                            (-1, -1),
                            (-1, 1),
                            (1, -1),
                            (1, 1),
                        ):
                            nr, nc = cr + dr, cc + dc
                            if (nr, nc) in cand_new and (nr, nc) not in connected_new:
                                connected_new.add((nr, nc))
                                frontier.append((nr, nc))
                    if 0 < len(connected_new) <= 8:
                        for r, c in connected_new:
                            self.unlocked_mask[r][c] = True
                        newly_unlocked = len(connected_new)
                else:
                    for r, c in cand_new:
                        self.unlocked_mask[r][c] = True
                    newly_unlocked = len(cand_new)

        open_floor_demoted = self._demote_open_floor(open_floor_cells)

        for coord_key, bonus in observed_grid.bag_bonuses.items():
            self.bag_bonuses.setdefault(coord_key, bonus)

        if round_num is not None and 1 <= int(round_num) <= 30:
            self.round_num = int(round_num)
        if gold is not None:
            self.gold = max(0, int(gold))
        if lives is not None:
            self.lives = max(0, int(lives))
        if trophies is not None:
            self.trophies = max(0, int(trophies))

        live_occ: set[Coord] = set(occupied_cells) if occupied_cells is not None else set()
        for obs_p in observed_grid.placed_items:
            if catalog is not None and obs_p.item_id in catalog.items:
                live_occ.update(obs_p.occupied_cells(catalog.get_item(obs_p.item_id)))
            else:
                live_occ.add(obs_p.origin)

        has_occ_signal = occupied_cells is not None or bool(observed_grid.placed_items)

        preserved = 0
        removed = 0
        kept: list[TrackedItem] = []
        for ti in self.placed_items:
            ti_cells = set(ti.occupied_cells(catalog))
            if not has_occ_signal or (ti_cells & live_occ):
                kept.append(ti)
                preserved += 1
            else:
                removed += 1
        self.placed_items = kept

        added = 0
        replaced = 0
        for obs_p in observed_grid.placed_items:
            if catalog is not None and obs_p.item_id in catalog.items:
                obs_cells = set(obs_p.occupied_cells(catalog.get_item(obs_p.item_id)))
                display_name = catalog.get_item(obs_p.item_id).name
            else:
                obs_cells = {obs_p.origin}
                display_name = None

            overlapping = [
                ti for ti in self.placed_items if set(ti.occupied_cells(catalog)) & obs_cells
            ]
            same_id_hits = [ti for ti in overlapping if ti.item_id == obs_p.item_id]
            if same_id_hits:
                if visual_authoritative:
                    # Update origin/rotation on the primary match and drop duplicate/shifted ghosts in these cells.
                    primary = same_id_hits[0]
                    primary.origin = obs_p.origin
                    primary.rotation = obs_p.rotation
                    stale_ids = {ti.instance_id for ti in overlapping if ti.instance_id != primary.instance_id}
                    if stale_ids:
                        self.placed_items = [
                            ti for ti in self.placed_items if ti.instance_id not in stale_ids
                        ]
                        replaced += 1
                continue

            if overlapping:
                overlap_ids = {ti.instance_id for ti in overlapping}
                self.placed_items = [
                    ti for ti in self.placed_items if ti.instance_id not in overlap_ids
                ]
                replaced += 1
            else:
                added += 1

            self.placed_items.append(
                TrackedItem(
                    instance_id=self._alloc_instance_id(obs_p.item_id),
                    item_id=obs_p.item_id,
                    origin=obs_p.origin,
                    rotation=obs_p.rotation,
                    acquired_round=self.round_num,
                    source="vision",
                    display_name=display_name,
                )
            )

        if observed_grid.storage_items or (visual_authoritative and storage_scanned):
            self.storage_items = list(observed_grid.storage_items)

        return {
            "newly_unlocked": newly_unlocked,
            "open_floor_demoted": open_floor_demoted,
            "preserved": preserved,
            "removed": removed,
            "added": added,
            "replaced": replaced,
        }

    # ------------------------------------------------------------------
    # Query & Export Helpers
    # ------------------------------------------------------------------

    def _demote_open_floor(self, open_floor_cells: set[Coord] | None) -> int:
        """Drop bag cells seen as empty open floor twice in a row. Returns cells demoted."""
        if open_floor_cells is None:
            return 0
        seen = {
            (c.row, c.col)
            for c in open_floor_cells
            if 0 <= c.row < self.rows and 0 <= c.col < self.cols
        }
        # A sighting streak breaks as soon as the cell stops reading as open floor.
        self._open_floor_votes = {
            k: self._open_floor_votes.get(k, 0) + 1 for k in seen if self.unlocked_mask[k[0]][k[1]]
        }
        demoted = 0
        for (r, c), votes in list(self._open_floor_votes.items()):
            if votes >= OPEN_FLOOR_CONFIRMATIONS:
                self.unlocked_mask[r][c] = False
                self.bag_bonuses.pop((r, c), None)
                del self._open_floor_votes[(r, c)]
                demoted += 1
        return demoted

    def unlocked_cell_count(self) -> int:
        """Return total number of unlocked cells on the board."""
        return sum(sum(1 for cell in row if cell) for row in self.unlocked_mask)

    def weapon_count(self, catalog: Catalog | None = None) -> int:
        """Return number of weapons currently placed on the board."""
        return sum(1 for ti in self.placed_items if ti.is_weapon(catalog))

    def stamina_weapon_count(self, catalog: Catalog | None = None) -> int:
        """Return number of stamina-consuming weapons currently placed on the board."""
        return sum(
            1
            for ti in self.placed_items
            if ti.is_weapon(catalog) and ti.effective_stamina_cost(catalog) > 0.0
        )

    def stamina_demand_per_sec(self, catalog: Catalog | None = None) -> float:
        """Return total stamina demand per second across all placed items."""
        total = 0.0
        for ti in self.placed_items:
            stam = ti.effective_stamina_cost(catalog)
            if stam <= 0.0:
                continue
            cd = ti.effective_cooldown(catalog)
            eff_cd = cd if cd > 0.0 else DEFAULT_COOLDOWN_FALLBACK
            total += stam / eff_cd
        return round(total, 4)

    def to_grid_state(self) -> GridState:
        """Export current board state as a `GridState`."""
        return GridState(
            rows=self.rows,
            cols=self.cols,
            unlocked_mask=[list(row) for row in self.unlocked_mask],
            bag_bonuses=dict(self.bag_bonuses),
            placed_items=[ti.to_placed_item() for ti in self.placed_items],
            storage_items=list(self.storage_items),
        )

    def to_game_state(
        self,
        screen: ScreenState = ScreenState.SHOP,
        shop_offers: list[ShopOffer] | None = None,
    ) -> GameState:
        """Export current board and HUD state as a `GameState`."""
        return GameState(
            screen=screen,
            round_num=self.round_num,
            gold=self.gold,
            lives=self.lives,
            trophies=self.trophies,
            grid=self.to_grid_state(),
            shop_offers=list(shop_offers) if shop_offers is not None else [],
        )

    def snapshot(
        self,
        cpstat: CPStatReport | dict[str, Any] | None = None,
        catalog: Catalog | None = None,
        won: bool | None = None,
    ) -> RoundSnapshot:
        """Build a serializable `RoundSnapshot` of the current state."""
        cpstat_dict: dict[str, Any] | None = None
        if cpstat is not None:
            if hasattr(cpstat, "model_dump"):
                cpstat_dict = cpstat.model_dump()
            elif isinstance(cpstat, dict):
                cpstat_dict = dict(cpstat)
        return RoundSnapshot(
            round_num=self.round_num,
            hero=self.hero,
            trophies=self.trophies,
            lives=self.lives,
            gold=self.gold,
            unlocked_cells=self.unlocked_cell_count(),
            placed_count=len(self.placed_items),
            storage_count=len(self.storage_items),
            weapon_count=self.weapon_count(catalog),
            stamina_demand_per_sec=self.stamina_demand_per_sec(catalog),
            placed_items=[ti.to_placed_item() for ti in self.placed_items],
            storage_items=list(self.storage_items),
            boons=list(self.boons),
            relics=list(self.relics),
            won=won,
            cpstat=cpstat_dict,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize full tracker state into a JSON-safe dictionary."""
        encoded_bonuses = [
            {
                "row": r,
                "col": c,
                "tags": list(tags),
                "value": val,
            }
            for (r, c), (tags, val) in sorted(self.bag_bonuses.items())
        ]
        return {
            "hero": self.hero,
            "round_num": self.round_num,
            "trophies": self.trophies,
            "lives": self.lives,
            "gold": self.gold,
            "rows": self.rows,
            "cols": self.cols,
            "unlocked_mask": self.unlocked_mask,
            "bag_bonuses": encoded_bonuses,
            "placed_items": [ti.model_dump(mode="json") for ti in self.placed_items],
            "storage_items": list(self.storage_items),
            "boons": list(self.boons),
            "relics": list(self.relics),
            "round_history": [snap.model_dump(mode="json") for snap in self.round_history],
            "next_seq": self._next_seq,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PersistentBoardTracker:
        """Reconstruct a `PersistentBoardTracker` from `to_dict()` output."""
        bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] = {}
        for entry in data.get("bag_bonuses", []):
            bonuses[(int(entry["row"]), int(entry["col"]))] = (
                tuple(str(t) for t in entry.get("tags", [])),
                float(entry.get("value", 0.0)),
            )
        tracker = cls(
            hero=str(data.get("hero", "ronan")),
            round_num=int(data.get("round_num", 1)),
            trophies=int(data.get("trophies", 0)),
            lives=int(data.get("lives", DEFAULT_STARTING_LIVES)),
            gold=int(data.get("gold", DEFAULT_STARTING_GOLD)),
            rows=int(data.get("rows", DEFAULT_ROWS)),
            cols=int(data.get("cols", DEFAULT_COLS)),
            unlocked_mask=data.get("unlocked_mask"),
            bag_bonuses=bonuses,
            placed_items=[
                TrackedItem.model_validate(item) for item in data.get("placed_items", [])
            ],
            storage_items=[str(x) for x in data.get("storage_items", [])],
            boons=[str(x) for x in data.get("boons", [])],
            relics=[str(x) for x in data.get("relics", [])],
            round_history=[
                RoundSnapshot.model_validate(s) for s in data.get("round_history", [])
            ],
        )
        tracker._next_seq = int(data.get("next_seq", len(tracker.placed_items) + 1))
        return tracker

    def save_json(self, path: Path | str) -> Path:
        """Persist tracker state to `path` as UTF-8 JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load_json(cls, path: Path | str) -> PersistentBoardTracker:
        """Load tracker state from a JSON file written by `save_json`."""
        target = Path(path)
        raw = json.loads(target.read_text(encoding="utf-8"))
        return cls.from_dict(raw)
