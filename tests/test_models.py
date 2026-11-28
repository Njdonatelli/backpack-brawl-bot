"""Unit tests for domain schemas and catalog loading."""

from __future__ import annotations

from backpack_brawl_bot.models import (
    Coord,
    GameState,
    GridState,
    ItemDef,
    PlacedItem,
    ScreenState,
    StarOffset,
    load_catalog,
    rotate_cells,
    rotate_stars,
    unique_rotations,
)


def test_rotate_cells_and_stars_consistency() -> None:
    # 1x2 horizontal item with a star to the right of (0, 1) -> (0, 2)
    cells = (Coord(row=0, col=0), Coord(row=0, col=1))
    stars = (StarOffset(row=0, col=2, tag_filter=("weapon",), bonus=2.0),)

    # 90 deg CW: cells become vertical (0, 0), (1, 0); star moves below to (2, 0)
    r90_cells = rotate_cells(cells, 90)
    r90_stars = rotate_stars(cells, stars, 90)
    assert set(r90_cells) == {Coord(row=0, col=0), Coord(row=1, col=0)}
    assert r90_stars[0].row == 2
    assert r90_stars[0].col == 0
    assert r90_stars[0].tag_filter == ("weapon",)

    # 180 deg CW: cells remain (0, 0), (0, 1); star moves to left (-1) -> normalized:
    # raw cells: (0,0), (0,-1) -> min_col = -1 -> shift +1 -> (0,1), (0,0)
    # raw star: (0,-2) -> shift +1 -> (0,-1)
    r180_cells = rotate_cells(cells, 180)
    r180_stars = rotate_stars(cells, stars, 180)
    assert set(r180_cells) == {Coord(row=0, col=0), Coord(row=0, col=1)}
    assert r180_stars[0].row == 0
    assert r180_stars[0].col == -1


def test_unique_rotations() -> None:
    # 1x1 symmetric item with no stars -> only [0]
    sq_cells = (Coord(row=0, col=0),)
    assert unique_rotations(sq_cells, ()) == [0]

    # 1x2 item with no stars -> [0, 90]
    bar_cells = (Coord(row=0, col=0), Coord(row=0, col=1))
    assert unique_rotations(bar_cells, ()) == [0, 90]

    # 1x2 item with asymmetric star -> all 4 rotations
    asym_stars = (StarOffset(row=0, col=2, tag_filter=("weapon",), bonus=1.0),)
    assert unique_rotations(bar_cells, asym_stars) == [0, 90, 180, 270]


def test_placed_item_occupied_and_star_cells() -> None:
    item = ItemDef(
        id="test_sword",
        name="Test Sword",
        cost=3,
        sell_value=1,
        rarity="common",
        tags=("weapon",),
        cells=(Coord(row=0, col=0), Coord(row=1, col=0)),
        stars=(StarOffset(row=0, col=1, tag_filter=("weapon",), bonus=2.0),),
        base_power=5.0,
    )
    placed = PlacedItem(
        instance_id="inst_1",
        item_id="test_sword",
        origin=Coord(row=2, col=3),
        rotation=90,
    )
    occupied = placed.occupied_cells(item)
    assert set(occupied) == {Coord(row=2, col=3), Coord(row=2, col=4)}

    star_cells = placed.star_cells(item)
    assert len(star_cells) == 1
    assert star_cells[0][0] == Coord(row=3, col=4)


def test_load_catalog_and_game_state() -> None:
    catalog = load_catalog()
    assert catalog.starter_seed is True
    assert len(catalog.items) >= 15
    assert len(catalog.recipes) >= 6
    assert "wooden_sword" in catalog.items
    assert "honed_sword" in catalog.recipes

    grid = GridState(
        rows=7,
        cols=9,
        unlocked_mask=[[True] * 9 for _ in range(7)],
    )
    state = GameState(screen=ScreenState.SHOP, round_num=1, gold=10, lives=5, trophies=0, grid=grid)
    assert state.screen == ScreenState.SHOP
