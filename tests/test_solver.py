"""Tests for OR-Tools CP-SAT placement solver, shop policy, and move planner."""

from __future__ import annotations

import time

from backpack_brawl_bot.models.catalog import load_catalog
from backpack_brawl_bot.models.schemas import (
    Coord,
    GameState,
    GridState,
    PlacedItem,
    PlacementSolution,
    ScreenState,
    ShopOffer,
)
from backpack_brawl_bot.solver import (
    PlacementSolver,
    build_move_plan,
    choose_shop_actions,
)


def _make_mask(rows: int, cols: int, *, default: bool = True) -> list[list[bool]]:
    return [[default for _ in range(cols)] for _ in range(rows)]


def test_star_synergy_maximization_rotates_item() -> None:
    """Wooden Sword (2x1, star at (0, 1) for weapon) rotates to hit Iron Dagger."""
    catalog = load_catalog()
    # 2x2 unlocked grid:
    # If dagger is at (0, 0) and sword is at col=1? No, sword is 2x1:
    # At rot=0, sword occupies (0,0),(1,0) and star is at (0,1).
    # At rot=180, sword occupies (0,1),(1,1) and star is at (1,0).
    # Either way, on a 2x2 grid with 1 sword + 1 dagger, solver must get 1 star hit!
    mask = _make_mask(2, 2, default=True)
    grid = GridState(
        rows=2,
        cols=2,
        unlocked_mask=mask,
        placed_items=[
            PlacedItem(instance_id="sword_1", item_id="wooden_sword", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="dagger_1", item_id="iron_dagger", origin=Coord(row=1, col=1)),
        ],
    )
    sol = PlacementSolver(time_limit_s=1.0).solve(grid, catalog)
    assert sol.status in ("OPTIMAL", "FEASIBLE")
    assert len(sol.placements) == 2
    assert sol.active_star_hits == 1


def test_non_overlap_and_unlocked_mask_enforced() -> None:
    """All placed item cells must be unlocked and mutually disjoint."""
    catalog = load_catalog()
    mask = _make_mask(4, 4, default=False)
    for r in range(1, 3):
        for c in range(1, 3):
            mask[r][c] = True
    # Only 2x2 unlocked: wooden_buckler (2x2) + iron_dagger (1x1) -> only buckler or dagger fits.
    grid = GridState(
        rows=4,
        cols=4,
        unlocked_mask=mask,
        placed_items=[
            PlacedItem(instance_id="buckler_1", item_id="wooden_buckler", origin=Coord(row=1, col=1)),
            PlacedItem(instance_id="dagger_1", item_id="iron_dagger", origin=Coord(row=0, col=0)),
        ],
    )
    sol = PlacementSolver(time_limit_s=1.0).solve(grid, catalog)
    occupied: set[Coord] = set()
    for p in sol.placements:
        item_def = catalog.get_item(p.item_id)
        for cell in p.occupied_cells(item_def):
            assert mask[cell.row][cell.col], f"Cell {cell} is locked!"
            assert cell not in occupied, f"Overlap at {cell}!"
            occupied.add(cell)
    assert len(sol.placements) == 1
    assert sol.unplaced_instance_ids == ["dagger_1"]


def test_recipe_adjacency_bonus() -> None:
    """Wooden Sword + Whetstone should be placed adjacent to trigger honed_sword recipe."""
    catalog = load_catalog()
    mask = _make_mask(3, 4, default=True)
    grid = GridState(
        rows=3,
        cols=4,
        unlocked_mask=mask,
        placed_items=[
            PlacedItem(instance_id="sword_1", item_id="wooden_sword", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="stone_1", item_id="whetstone", origin=Coord(row=2, col=3)),
        ],
    )
    sol = PlacementSolver(time_limit_s=1.0).solve(grid, catalog)
    assert ("sword_1", "stone_1") in sol.craft_pairs


def test_graceful_partial_placement_and_empty_boards() -> None:
    """Empty board, all-locked board, and oversized items do not fail."""
    catalog = load_catalog()
    solver = PlacementSolver(time_limit_s=0.5)

    # Empty board
    empty_grid = GridState(rows=3, cols=3, unlocked_mask=_make_mask(3, 3, default=True))
    sol_empty = solver.solve(empty_grid, catalog)
    assert sol_empty.placements == []
    assert sol_empty.unplaced_instance_ids == []

    # No unlocked cells
    locked_grid = GridState(
        rows=3,
        cols=3,
        unlocked_mask=_make_mask(3, 3, default=False),
        storage_items=["iron_dagger"],
    )
    sol_locked = solver.solve(locked_grid, catalog)
    assert sol_locked.placements == []
    assert len(sol_locked.unplaced_instance_ids) == 1

    # Oversized item (2x2 buckler on 1x3 unlocked strip) + 1x1 dagger
    strip_mask = _make_mask(3, 3, default=False)
    strip_mask[0] = [True, True, True]
    strip_grid = GridState(
        rows=3,
        cols=3,
        unlocked_mask=strip_mask,
        storage_items=["wooden_buckler", "iron_dagger"],
    )
    sol_strip = solver.solve(strip_grid, catalog)
    assert len(sol_strip.placements) == 1
    assert sol_strip.placements[0].item_id == "iron_dagger"
    assert len(sol_strip.unplaced_instance_ids) == 1


def test_swap_cycle_resolution_collision_free() -> None:
    """Swapping two items on the board stages one through storage without collisions."""
    catalog = load_catalog()
    mask = _make_mask(3, 3, default=True)
    current = GridState(
        rows=3,
        cols=3,
        unlocked_mask=mask,
        placed_items=[
            PlacedItem(instance_id="a", item_id="iron_dagger", origin=Coord(row=0, col=0), rotation=0),
            PlacedItem(instance_id="b", item_id="red_apple", origin=Coord(row=0, col=1), rotation=0),
        ],
    )
    target = PlacementSolution(
        status="OPTIMAL",
        objective_value=6.0,
        placements=[
            PlacedItem(instance_id="a", item_id="iron_dagger", origin=Coord(row=0, col=1), rotation=90),
            PlacedItem(instance_id="b", item_id="red_apple", origin=Coord(row=0, col=0), rotation=0),
        ],
        unplaced_instance_ids=[],
        active_star_hits=0,
        craft_pairs=[],
        solve_ms=1.0,
    )
    ops = build_move_plan(current, target, catalog)
    assert any(op.kind == "move_to_storage" for op in ops)
    assert any(op.kind == "move_from_storage" for op in ops)

    # Simulate every step and verify no cell ever has >1 item.
    board: dict[Coord, str] = {}
    for p in current.placed_items:
        for cell in p.occupied_cells(catalog.get_item(p.item_id)):
            board[cell] = p.instance_id

    for op in ops:
        if op.kind == "move_to_storage":
            assert op.src_cell is not None
            assert op.src_cell in board
            del board[op.src_cell]
        elif op.kind == "move_on_board":
            assert op.src_cell is not None and op.dst_cell is not None
            inst = board.pop(op.src_cell)
            assert op.dst_cell not in board, f"Collision at {op.dst_cell}!"
            board[op.dst_cell] = inst
        elif op.kind == "move_from_storage":
            assert op.dst_cell is not None and op.item_id is not None
            assert op.dst_cell not in board, f"Collision at {op.dst_cell}!"
            board[op.dst_cell] = op.item_id


def test_shop_policy_prioritizes_craft_completing_buy() -> None:
    """ShopPolicy should rank buying whetstone #1 when wooden_sword is owned."""
    catalog = load_catalog()
    mask = _make_mask(4, 4, default=True)
    state = GameState(
        screen=ScreenState.SHOP,
        round_num=2,
        gold=6,
        grid=GridState(
            rows=4,
            cols=4,
            unlocked_mask=mask,
            placed_items=[
                PlacedItem(instance_id="sword_1", item_id="wooden_sword", origin=Coord(row=0, col=0)),
            ],
        ),
        shop_offers=[
            ShopOffer(slot_index=0, item_id="red_apple", cost=2, confidence=0.95),
            ShopOffer(slot_index=1, item_id="whetstone", cost=4, confidence=0.95),
        ],
    )
    actions = choose_shop_actions(state, catalog)
    buy_actions = [a for a in actions if a.op.kind == "buy"]
    assert buy_actions
    assert buy_actions[0].op.item_id == "whetstone"
    assert "honed_sword" in buy_actions[0].reason


def test_12_item_7x9_solve_under_1s() -> None:
    """12-item 7x9 backpack solve completes in under 1.0s."""
    catalog = load_catalog()
    mask = _make_mask(7, 9, default=True)
    items = [
        "wooden_sword",
        "iron_dagger",
        "iron_dagger",
        "whetstone",
        "leather_cap",
        "healing_herb",
        "red_apple",
        "empty_flask",
        "hunters_bow",
        "wooden_buckler",
        "iron_dagger",
        "red_apple",
    ]
    grid = GridState(rows=7, cols=9, unlocked_mask=mask, storage_items=items)
    t0 = time.perf_counter()
    sol = PlacementSolver(time_limit_s=0.75, num_search_workers=1).solve(grid, catalog)
    elapsed = time.perf_counter() - t0
    assert sol.status in ("OPTIMAL", "FEASIBLE")
    assert len(sol.placements) >= 10
    assert elapsed < 1.0


def test_phase3_distinct_star_types_multi_cell_cap_multi_recipes_and_bags() -> None:
    """Verify Phase 3 placement upgrades: distinct-target & distinct-Food star caps, multi_recipes, 34 bags."""
    from backpack_brawl_bot.models.catalog_compiler import load_compiled_catalog
    from backpack_brawl_bot.models.schemas import ItemDef, StarOffset
    from backpack_brawl_bot.solver.placement import build_grid_bag_bonuses

    cat = load_compiled_catalog()

    # 1. Distinct-Food star cap (`apple` has `requires_distinct_star_types=True`):
    # Two identical `banana` copies touching `apple`'s stars must count as at most 1 hit,
    # and a second `apple` must count as 0 hits (`of another type`).
    mask_3x3 = _make_mask(3, 3, default=True)
    grid_dup_food = GridState(
        rows=3,
        cols=3,
        unlocked_mask=mask_3x3,
        storage_items=["apple", "banana", "banana"],
    )
    sol_dup = PlacementSolver(time_limit_s=1.0, num_search_workers=1).solve(grid_dup_food, cat)
    # apple hits at most 1 banana (1) + each banana hits apple (2) -> total <= 3 (NOT 4!)
    assert sol_dup.active_star_hits <= 3

    grid_self_food = GridState(
        rows=3,
        cols=3,
        unlocked_mask=mask_3x3,
        storage_items=["apple", "apple"],
    )
    sol_self = PlacementSolver(time_limit_s=1.0, num_search_workers=1).solve(grid_self_food, cat)
    assert sol_self.active_star_hits == 0

    # 2. Multi-cell target non-double-counting: a 2x2 target touching 2 stars of one source
    # must score at most 1 star hit from that source.
    src_item = ItemDef(
        id="test_star_src",
        name="Test Star Src",
        cost=4,
        sell_value=2,
        rarity="rare",
        tags=("accessory",),
        cells=(Coord(row=0, col=0),),
        stars=(
            StarOffset(row=0, col=1, tag_filter=("armor",), bonus=5.0),
            StarOffset(row=1, col=1, tag_filter=("armor",), bonus=5.0),
        ),
        base_power=2.0,
    )
    big_armor = ItemDef(
        id="test_big_armor",
        name="Test Big Armor",
        cost=4,
        sell_value=2,
        rarity="rare",
        tags=("armor",),
        cells=(Coord(row=0, col=0), Coord(row=0, col=1), Coord(row=1, col=0), Coord(row=1, col=1)),
        stars=(),
        base_power=4.0,
    )
    from backpack_brawl_bot.models.catalog import Catalog

    mini_cat = Catalog(items={"test_star_src": src_item, "test_big_armor": big_armor}, recipes={})
    sol_mc = PlacementSolver(time_limit_s=1.0, num_search_workers=1).solve(
        GridState(rows=3, cols=3, unlocked_mask=mask_3x3, storage_items=["test_star_src", "test_big_armor"]),
        mini_cat,
    )
    assert sol_mc.active_star_hits == 1

    # 3. 3-ingredient `multi_recipes` craft-adjacency bonus places ingredients touching hub.
    # (`leather_belt`, `starbloom`, `starbloom`) -> `belt_of_firethrowing`
    grid_multi = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_make_mask(4, 4, default=True),
        storage_items=["leather_belt", "starbloom", "starbloom"],
    )
    sol_multi = PlacementSolver(time_limit_s=1.0, num_search_workers=1).solve(grid_multi, cat)
    assert len(sol_multi.craft_pairs) >= 2

    # 4. Unified 34-bag bonus helper: `medium_bag` produces 0 bonuses while `pumpkin_patch` &
    # `retiarius_net` produce their real ability-parsed cell bonuses.
    bonuses = build_grid_bag_bonuses(
        [
            PlacedItem(instance_id="m1", item_id="medium_bag", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="p1", item_id="pumpkin_patch", origin=Coord(row=2, col=4)),
        ],
        cat,
    )
    assert (0, 0) not in bonuses
    assert (2, 4) in bonuses and "pumpkin" in bonuses[(2, 4)][0] and bonuses[(2, 4)][1] > 0.0
