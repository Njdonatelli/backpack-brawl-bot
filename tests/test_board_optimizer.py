"""Unit tests for board configuration confirmation, star-optimal orientation, and Backpack Layer bag moves."""

from __future__ import annotations

import numpy as np

from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.models import (
    Catalog,
    Coord,
    GameState,
    GridState,
    ItemDef,
    PlacedItem,
    ScreenState,
    StarOffset,
    load_catalog,
)
from backpack_brawl_bot.solver import (
    BagReconfigMove,
    assess_board_configuration,
    plan_bag_reconfiguration,
    rank_star_optimal_targets,
)
from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary, load_calibration


def _make_mask(coords: list[tuple[int, int]], rows: int = 6, cols: int = 9) -> list[list[bool]]:
    mask = [[False] * cols for _ in range(rows)]
    for r, c in coords:
        mask[r][c] = True
    return mask


def test_star_optimal_placement_prefers_surrounded_center_and_optimal_rotation() -> None:
    # 1x1 ring with 4 orthogonal stars (like Mana Ring in Nick's screenshot).
    ring = ItemDef(
        id="star_ring",
        name="Star Ring",
        rarity="rare",
        base_power=5.0,
        cost=5,
        sell_value=2,
        cells=(Coord(row=0, col=0),),
        stars=(
            StarOffset(row=-1, col=0, bonus=2.0),
            StarOffset(row=1, col=0, bonus=2.0),
            StarOffset(row=0, col=-1, bonus=2.0),
            StarOffset(row=0, col=1, bonus=2.0),
        ),
        tags=("accessory",),
    )
    sword = ItemDef(
        id="test_sword",
        name="Test Sword",
        rarity="common",
        base_power=4.0,
        cost=4,
        sell_value=2,
        cells=(Coord(row=0, col=0),),
        tags=("weapon",),
    )
    # 1x1 directional booster whose single star points RIGHT (0, +1) at rot=0.
    whet = ItemDef(
        id="dir_booster",
        name="Directional Booster",
        rarity="common",
        base_power=3.0,
        cost=3,
        sell_value=1,
        cells=(Coord(row=0, col=0),),
        stars=(StarOffset(row=0, col=1, tag_filter=("weapon",), bonus=3.0),),
        tags=("accessory",),
    )
    catalog = Catalog(items={"star_ring": ring, "test_sword": sword, "dir_booster": whet}, recipes={})

    # 3x3 unlocked center + 1 unlocked edge cell at (0, 8).
    unlocked = _make_mask([(r, c) for r in (1, 2, 3) for c in (3, 4, 5)] + [(0, 8)])
    # Place 4 weapons surrounding center (2, 4).
    placed = [
        PlacedItem(instance_id="w1", item_id="test_sword", origin=Coord(row=1, col=4)),
        PlacedItem(instance_id="w2", item_id="test_sword", origin=Coord(row=3, col=4)),
        PlacedItem(instance_id="w3", item_id="test_sword", origin=Coord(row=2, col=3)),
        PlacedItem(instance_id="w4", item_id="test_sword", origin=Coord(row=2, col=5)),
    ]
    occ = {p.origin for p in placed}
    empty = [Coord(row=0, col=8), Coord(row=2, col=4), Coord(row=1, col=3)]

    ranked_ring = rank_star_optimal_targets(
        unlocked, empty, ring, catalog=catalog, placed_items=placed, occupied_cells=occ
    )
    assert ranked_ring[0].origin == Coord(row=2, col=4)
    assert ranked_ring[0].outgoing_star_hits == 4

    # Directional booster placed ONLY at (2, 6) next to weapon at (2, 5): MUST rotate 180° to point LEFT!
    unlocked_dir = _make_mask([(2, 5), (2, 6)])
    placed_dir = [PlacedItem(instance_id="w4", item_id="test_sword", origin=Coord(row=2, col=5))]
    ranked_dir = rank_star_optimal_targets(
        unlocked_dir,
        [Coord(row=2, col=6)],
        whet,
        catalog=catalog,
        placed_items=placed_dir,
        occupied_cells={Coord(row=2, col=5)},
    )
    assert ranked_dir[0].origin == Coord(row=2, col=6)
    assert ranked_dir[0].rotation == 180
    assert ranked_dir[0].outgoing_star_hits == 1


def test_plan_bag_reconfiguration_moves_empty_fanny_pack_to_fit_2x2_item() -> None:
    # Center Champion Bag (2..3, 4..6) is FULL.
    # Row 4, col 4..6 has 1 empty row? Let's model fragmented empty bags:
    # - Empty 1x3 horizontal Fanny Pack at (4, 1..3)
    # - Empty 1x2 pouch at (3, 3) + (4, 3)? Better:
    #   Occupied Champion Bag: (2..3, 4..6)
    #   Empty 1x3 horizontal Fanny Pack at (4, 4..6)
    #   Empty 1x3 horizontal Fanny Pack at (1, 4..6) -> NO 2x2 pocket anywhere (only two separate 1x3 rows!)
    # Moving the empty 1x3 bag from (1, 4..6) down to (5, 4..6) creates TWO brand-new 2x2 pockets at (4..5, 4..6)!
    coords = (
        [(r, c) for r in (2, 3) for c in (4, 5, 6)]
        + [(1, 4), (1, 5), (1, 6)]
        + [(4, 4), (4, 5), (4, 6)]
    )
    mask = _make_mask(coords)
    occ = {Coord(row=r, col=c) for r in (2, 3) for c in (4, 5, 6)}
    shape_2x2 = (Coord(row=0, col=0), Coord(row=0, col=1), Coord(row=1, col=0), Coord(row=1, col=1))

    move = plan_bag_reconfiguration(mask, occ, target_shape=shape_2x2)
    assert move is not None
    assert move.reason == "fits_target_item"
    assert move.new_2x2_pockets >= 1
    assert move.largest_pocket_after >= 6
    # Must NEVER touch occupied cells or Champion Bag (2..3, 4..6).
    assert not any(c in occ for c in move.src_cells)


def test_assess_board_configuration_flags_suboptimal_star_item_and_confirms_after_fix() -> None:
    ring = ItemDef(
        id="star_ring",
        name="Star Ring",
        rarity="rare",
        base_power=5.0,
        cost=5,
        sell_value=2,
        cells=(Coord(row=0, col=0),),
        stars=(
            StarOffset(row=-1, col=0, bonus=2.0),
            StarOffset(row=1, col=0, bonus=2.0),
            StarOffset(row=0, col=-1, bonus=2.0),
            StarOffset(row=0, col=1, bonus=2.0),
        ),
        tags=("accessory",),
    )
    sword = ItemDef(
        id="test_sword",
        name="Test Sword",
        rarity="common",
        base_power=4.0,
        cost=4,
        sell_value=2,
        cells=(Coord(row=0, col=0),),
        tags=("weapon",),
    )
    catalog = Catalog(items={"star_ring": ring, "test_sword": sword}, recipes={})
    mask = _make_mask([(r, c) for r in (1, 2, 3) for c in (3, 4, 5)] + [(0, 8)])

    # Sub-optimal: Star Ring sitting on isolated edge (0, 8) -> 0/4 stars!
    placed_bad = [
        PlacedItem(instance_id="ring_1", item_id="star_ring", origin=Coord(row=0, col=8)),
        PlacedItem(instance_id="w1", item_id="test_sword", origin=Coord(row=1, col=4)),
        PlacedItem(instance_id="w2", item_id="test_sword", origin=Coord(row=3, col=4)),
        PlacedItem(instance_id="w3", item_id="test_sword", origin=Coord(row=2, col=3)),
        PlacedItem(instance_id="w4", item_id="test_sword", origin=Coord(row=2, col=5)),
    ]
    grid_bad = GridState(rows=6, cols=9, unlocked_mask=mask, placed_items=placed_bad)
    assess_bad = assess_board_configuration(grid_bad, catalog)
    assert assess_bad.items_optimally_placed is False
    assert assess_bad.active_star_hits == 0
    assert assess_bad.max_achievable_star_hits == 4
    assert len(assess_bad.star_moves) == 1
    assert assess_bad.star_moves[0].dst_origin == Coord(row=2, col=4)
    assert assess_bad.star_moves[0].star_gain == 4

    # Optimal: Star Ring relocated to center (2, 4) -> 4/4 stars, confirmation passes!
    placed_good = [
        PlacedItem(instance_id="ring_1", item_id="star_ring", origin=Coord(row=2, col=4)),
        *placed_bad[1:],
    ]
    grid_good = GridState(rows=6, cols=9, unlocked_mask=mask, placed_items=placed_good)
    assess_good = assess_board_configuration(grid_good, catalog)
    assert assess_good.items_optimally_placed is True
    assert assess_good.active_star_hits == 4
    assert assess_good.star_efficiency == 1.0


def test_execute_bag_reconfig_uses_storage_backpack_layer_toggle_safely() -> None:
    cal_base = load_calibration()
    cal = cal_base.scale_to(1600, 720)
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    before_mask = _make_mask(
        [(r, c) for r in (2, 3) for c in (4, 5, 6)]
        + [(1, 4), (1, 5), (1, 6)]
        + [(4, 4), (4, 5), (4, 6)]
    )
    after_mask = _make_mask(
        [(r, c) for r in (2, 3) for c in (4, 5, 6)]
        + [(4, 4), (4, 5), (4, 6)]
        + [(5, 4), (5, 5), (5, 6)]
    )

    class _BagMoveRec(BoardRecognizer):
        def detect_unlocked_mask(self, image: np.ndarray) -> list[list[bool]]:
            del image
            return after_mask

        def detect_occupied_cells(self, image: np.ndarray, unlocked_mask: list[list[bool]]) -> set[Coord]:
            del image, unlocked_mask
            return {Coord(row=2, col=4), Coord(row=2, col=5)}

    ctrl = DryRunController(frames=[frame], resolution=(720, 1600))
    action = BackpackShopTurnAction(
        recognizer=_BagMoveRec(cal=cal_base, templates=TemplateLibrary(), catalog=catalog),
        catalog=catalog,
        calibration=cal_base,
        controller=ctrl,
        settle_delay_s=0.0,
        hero="ronan",
    )
    state = GameState(
        screen=ScreenState.SHOP,
        round_num=5,
        gold=6,
        grid=GridState(rows=6, cols=9, unlocked_mask=before_mask),
    )
    move = BagReconfigMove(
        src_cells=(Coord(row=1, col=4), Coord(row=1, col=5), Coord(row=1, col=6)),
        dst_cells=(Coord(row=5, col=4), Coord(row=5, col=5), Coord(row=5, col=6)),
        rotation_steps=0,
        bag_height_cells=1,
        new_2x2_pockets=2,
        largest_pocket_before=3,
        largest_pocket_after=6,
        reason="fits_target_item",
    )
    ops: list[dict[str, object]] = []
    ok, _after_f, updated_state = action._execute_bag_reconfig(move, frame, state, cal, ops)
    assert ok is True
    assert updated_state.grid.unlocked_mask[5][4] is True
    assert ops[-1]["kind"] == "reconfig_bag" and ops[-1]["ok"] is True

    # Verify exact 5-step gesture sequence:
    # 1. click Storage ▲ (y ~ 1365)
    # 2. click Backpack Layer toggle ON (x ~ 601, y ~ 920)
    # 3. drag bag inside open-Storage shifted grid (src_y shifted up by 480px!)
    # 4. click Backpack Layer toggle OFF
    # 5. click Storage ▼ close (y ~ 884)
    g = ctrl.gesture_log
    assert [op["op"] for op in g] == ["click", "click", "drag", "click", "click"]
    assert g[0]["y"] > 1300
    assert g[1]["x"] > 550 and 850 < g[1]["y"] < 980
    assert g[2]["y1"] < 600  # Open-Storage shifted board!
    assert g[3]["x"] == g[1]["x"] and g[3]["y"] == g[1]["y"]
    assert 820 < g[4]["y"] < 940
