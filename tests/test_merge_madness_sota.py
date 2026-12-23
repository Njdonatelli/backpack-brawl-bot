"""Unit tests for SOTA 2048EndgameTablebase bridge, 1752x2800 ROI, theme isolation, and leaderboard guards."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from backpack_brawl_bot.automation.merge_madness_runner import (
    _detect_mm_theme,
    _handle_choose_progress,
    _parse_top_bar_gems,
    _read_leaderboard_status,
    _templates_dir_for_theme,
)
from backpack_brawl_bot.solver.merge_madness_solver import (
    Sota2048Engine,
    apply_move,
    resolve_mm_board_roi,
)
from backpack_brawl_bot.vision.ocr import OcrBox


def test_resolve_mm_board_roi_tablet_vs_phone() -> None:
    assert resolve_mm_board_roi(1752, 2800) == (0.1832, 0.3007, 0.8179, 0.6979)
    assert resolve_mm_board_roi(1080, 2400) == (0.068, 0.305, 0.932, 0.692)


def test_unbounded_tier_16_and_17_merges() -> None:
    b15 = [[15, 15, 14, 13], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    nb16, sc16, ok16 = apply_move(b15, "left")
    assert ok16 is True
    assert nb16[0] == [16, 14, 13, 0]
    assert sc16 == (1 << 17)

    # Tier 16 + Tier 15 must NOT merge; Tier 16 + Tier 16 merges cleanly to Tier 17 (131072).
    b16_15 = [[16, 15, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    _, _, ok_no = apply_move(b16_15, "left")
    assert ok_no is False
    b16_16 = [[16, 16, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    nb17, _, ok17 = apply_move(b16_16, "left")
    assert ok17 is True
    assert nb17[0][0] == 17


def test_sota_engine_fallback_when_missing_runtime(tmp_path: Path) -> None:
    with Sota2048Engine(egtb_root=tmp_path / "nonexistent") as eng:
        assert eng.is_available is False
        board = [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        d, src = eng.choose_move(board)
        assert src == "fallback_expectimax"
        assert d is not None
        assert apply_move(board, d)[2] is True


def test_sota_engine_native_if_installed() -> None:
    with Sota2048Engine(time_ratio=0.25) as eng:
        if not eng.is_available:
            return
        board = [
            [11, 10, 9, 8],
            [4, 5, 6, 7],
            [3, 2, 1, 0],
            [1, 0, 0, 0],
        ]
        d, src = eng.choose_move(board)
        assert d in ("up", "down", "left", "right")
        assert src != "fallback_expectimax"
        assert apply_move(board, d)[2] is True


def test_theme_and_gems_and_choose_progress_guards() -> None:
    fh, fw = 2800, 1752
    boxes = [
        OcrBox(text="31", score=1.0, x=960, y=58, w=50, h=40),
        OcrBox(text="486", score=1.0, x=1190, y=58, w=70, h=40),
        OcrBox(text="371579", score=1.0, x=1460, y=58, w=120, h=40),
        OcrBox(text="Merge Madness", score=1.0, x=240, y=620, w=300, h=40),
        OcrBox(text="Ratapocalypse!", score=1.0, x=200, y=700, w=220, h=40),
    ]
    assert _parse_top_bar_gems(boxes, fh, fw) == 486
    assert _detect_mm_theme(boxes, fh, fw) == "ratapocalypse"
    assert _templates_dir_for_theme("Ratapocalypse!") == Path("data/mm_tier_templates/ratapocalypse")

    # KI-01: Choose Progress with Upload only -> must never click and must return cloud_sync_needs_human.
    ctrl = MagicMock()
    upload_only = [
        OcrBox(text="Choose Progress", score=1.0, x=600, y=600, w=400, h=60),
        OcrBox(text="Upload to Cloud", score=1.0, x=400, y=1620, w=350, h=80),
    ]
    assert _handle_choose_progress(ctrl, upload_only) == "cloud_sync_needs_human"
    assert not ctrl.click.called

    # Choose Progress with Get from Cloud -> clicks Get from Cloud only.
    both = upload_only + [OcrBox(text="Get from Cloud", score=1.0, x=1000, y=1620, w=350, h=80)]
    assert _handle_choose_progress(ctrl, both) == "get_from_cloud"
    ctrl.click.assert_called_once_with(1175, 1660)


def test_read_leaderboard_status_parses_top1_and_player_row() -> None:
    fh, fw = 2800, 1752
    frame = np.zeros((fh, fw, 3), dtype=np.uint8)
    ctrl = MagicMock()
    ctrl.screencap.return_value = frame
    lb_boxes = [
        OcrBox(text="Leaderboard", score=1.0, x=1200, y=2420, w=220, h=50),
        OcrBox(text="1", score=1.0, x=150, y=1020, w=40, h=40),
        OcrBox(text="164280", score=1.0, x=1380, y=1020, w=140, h=40),
        OcrBox(text="2", score=1.0, x=150, y=1200, w=40, h=40),
        OcrBox(text="161858", score=1.0, x=1380, y=1200, w=140, h=40),
        OcrBox(text="[DG] Kergimity Schmicket", score=1.0, x=320, y=2200, w=500, h=40),
        OcrBox(text="116", score=1.0, x=300, y=2200, w=60, h=40),
        OcrBox(text="245000", score=1.0, x=1380, y=2200, w=140, h=40),
    ]
    detect_boxes = MagicMock(side_effect=[lb_boxes, lb_boxes])
    _, top1, my_rank, my_score = _read_leaderboard_status(ctrl, detect_boxes, frame)
    assert top1 == 164280
    assert my_rank == 116
    assert my_score == 245000
