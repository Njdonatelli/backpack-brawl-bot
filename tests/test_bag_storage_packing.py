"""Unit tests for v54 bag expansion, 2x2 pocket preservation, and Storage contiguous-pocket filtering."""

from __future__ import annotations

import numpy as np

from backpack_brawl_bot.automation.actions import (
    _bag_candidate_targets,
    _board_candidate_targets,
    _cell_center,
    _find_storage_item_blobs,
    _has_contiguous_pocket,
)
from backpack_brawl_bot.models.schemas import Coord, ItemDef
from backpack_brawl_bot.solver.board_optimizer import rank_star_optimal_targets
from backpack_brawl_bot.vision import CalibrationConfig, load_calibration


def _make_cal() -> CalibrationConfig:
    return load_calibration()


def test_has_contiguous_pocket_handles_rotations_and_fragmented_boards() -> None:
    # 11 scattered empty cells: a 1x2 vertical, a 1x2 horizontal, and isolated 1x1s — NO 2x2 or 2x3!
    fragmented = [
        Coord(row=0, col=0),
        Coord(row=1, col=0),  # 2x1
        Coord(row=0, col=2),
        Coord(row=0, col=3),  # 1x2
        Coord(row=2, col=2),
        Coord(row=2, col=4),
        Coord(row=3, col=1),
        Coord(row=4, col=0),
        Coord(row=4, col=2),
        Coord(row=4, col=4),
        Coord(row=5, col=3),
    ]
    assert _has_contiguous_pocket(fragmented, 1, 1) is True
    assert _has_contiguous_pocket(fragmented, 1, 2) is True
    assert _has_contiguous_pocket(fragmented, 2, 1) is True
    assert _has_contiguous_pocket(fragmented, 2, 2) is False
    assert _has_contiguous_pocket(fragmented, 2, 3) is False

    # Add a rotated 2x3 (3 cols x 2 rows) pocket
    with_pocket = [
        Coord(row=r, col=c) for r in (0, 1) for c in (0, 1, 2)
    ]
    assert _has_contiguous_pocket(with_pocket, 2, 3) is True
    assert _has_contiguous_pocket(with_pocket, 3, 2) is True
    assert _has_contiguous_pocket(with_pocket, 2, 2) is True
    assert _has_contiguous_pocket(with_pocket, 3, 3) is False


def test_bag_candidate_targets_prefers_closing_l_corner_over_dangling_edge() -> None:
    cal = _make_cal()
    # Unlock rows 0..3 cols 4..6 (including Champion's Bag 2..3, 4..6) plus rows 0..1 cols 2..3:
    # creates an L-corner at rows 2..3 cols 2..3 (4 shared edges) vs rows 0..1 cols 7..8 (2 shared edges).
    mask = [[False] * 9 for _ in range(6)]
    for r in range(4):
        for c in (4, 5, 6):
            mask[r][c] = True
    for r in (0, 1):
        for c in (2, 3):
            mask[r][c] = True

    targets = _bag_candidate_targets(cal, mask)
    assert targets
    pts = [
        _cell_center(cal, Coord(row=rr, col=cc))
        for rr in (2, 3)
        for cc in (2, 3)
    ]
    expected_xy = (round(sum(p[0] for p in pts) / 4), round(sum(p[1] for p in pts) / 4))
    assert targets[0] == expected_xy


def test_bag_candidate_targets_protects_ronan_champion_bag_cols_4_to_6() -> None:
    cal = _make_cal()
    # Even if OCR misses Champion's Bag cells (2..3, 4..6), they must never be targeted by a 2x2 bag.
    mask = [[False] * 9 for _ in range(6)]
    targets = _bag_candidate_targets(cal, mask)
    for forbidden_c in (3, 4, 5, 6):
        pts = [
            _cell_center(cal, Coord(row=rr, col=cc))
            for rr in (2, 3)
            for cc in (forbidden_c, forbidden_c + 1)
        ]
        bad_xy = (round(sum(p[0] for p in pts) / 4), round(sum(p[1] for p in pts) / 4))
        assert bad_xy not in targets


def test_find_storage_item_blobs_tags_dark_green_champion_bag() -> None:
    cal = _make_cal().scale_to(1600, 720)
    frame = np.full((1600, 720, 3), (25, 22, 20), dtype=np.uint8)
    # Dark green 2x3 Champion's Bag blob in Storage (BGR=(35, 78, 38) -> H~62, S~140, V~78)
    frame[1380:1540, 260:470] = (35, 78, 38)
    blobs = _find_storage_item_blobs(frame, cal)
    assert blobs and blobs[0]["is_likely_bag"] is True


def test_board_candidate_targets_1x1_fills_scrap_before_breaking_2x2_pocket() -> None:
    cal = _make_cal()
    mask = [[True] * 9 for _ in range(6)]
    # Open 2x2 pocket at rows 2..3 cols 4..5, plus one isolated 1x1 scrap at (0, 0)
    empty = [
        Coord(row=2, col=4),
        Coord(row=2, col=5),
        Coord(row=3, col=4),
        Coord(row=3, col=5),
        Coord(row=0, col=0),
    ]
    targets = _board_candidate_targets(cal, mask, empty, is_2x2=False, is_1x1=True)
    assert targets[0] == _cell_center(cal, Coord(row=0, col=0))


def test_rank_star_optimal_targets_packs_1x1_into_alcove_preserving_2x2() -> None:
    mask = [[True] * 6 for _ in range(5)]
    # Open 2x2 pocket at rows 1..2 cols 2..3, plus tight 1x1 alcove at (0, 0)
    empty = [
        Coord(row=1, col=2),
        Coord(row=1, col=3),
        Coord(row=2, col=2),
        Coord(row=2, col=3),
        Coord(row=0, col=0),
    ]
    item_1x1 = ItemDef(
        id="sun_orb",
        name="Sun Orb",
        category="accessory",
        rarity="common",
        cost=3,
        sell_value=1,
        tags=("accessory",),
        base_power=2.0,
        cells=(Coord(row=0, col=0),),
        stars=(),
    )
    ranked = rank_star_optimal_targets(
        item_def=item_1x1,
        unlocked_mask=mask,
        empty_cells=empty,
        placed_items=[],
        catalog=None,
    )
    assert ranked
    assert ranked[0].origin == Coord(row=0, col=0)
