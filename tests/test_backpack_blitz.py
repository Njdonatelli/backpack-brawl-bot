from __future__ import annotations

import cv2
import numpy as np

from backpack_brawl_bot.automation.backpack_blitz_runner import (
    _dismiss_blitz_end_safely,
    _parse_blitz_cumulative_score,
    _parse_game_over_score,
    _parse_hud_tickets_and_gems,
)
from backpack_brawl_bot.solver.backpack_blitz_solver import (
    BLUE,
    BOARD_SIDE,
    BOMB,
    CYAN,
    EMPTY,
    GREEN,
    ORANGE,
    PORTAL,
    PURPLE,
    RED,
    ROCKET,
    YELLOW,
    BlitzBoardReader,
    choose_best_blitz_move,
    choose_disjoint_blitz_moves,
    rank_blitz_moves,
)
from backpack_brawl_bot.vision.ocr import OcrBox


def _make_hsv_patch(h: int, s: int, v: int, size: int = 24) -> np.ndarray:
    patch = np.zeros((size, size, 3), dtype=np.uint8)
    patch[:, :, 0] = h
    patch[:, :, 1] = s
    patch[:, :, 2] = v
    return patch


def test_classify_all_seven_gems_and_reject_brown_tile() -> None:
    cases = [
        (176, 200, 176, RED),
        (53, 144, 125, GREEN),
        (22, 180, 245, YELLOW),
        (142, 168, 210, PURPLE),
        (111, 194, 188, BLUE),
        (92, 180, 220, CYAN),
        (14, 210, 220, ORANGE),
        # Dark brown checkerboard background must NOT classify as Orange
        (14, 160, 83, EMPTY),
    ]
    for h, s, v, expected in cases:
        tile, _conf = BlitzBoardReader._classify_cell_hsv(_make_hsv_patch(h, s, v))
        assert tile == expected, f"HSV=({h},{s},{v}) got {tile}, expected {expected}"


def test_classify_special_powerups_rocket_bomb_portal() -> None:
    # Rocket: half red, half yellow
    rocket = np.zeros((24, 24, 3), dtype=np.uint8)
    rocket[:, :12] = (176, 210, 200)
    rocket[:, 12:] = (24, 200, 240)
    tile, _ = BlitzBoardReader._classify_cell_hsv(rocket)
    assert tile == ROCKET

    # Bomb: dark neutral charcoal sphere
    bomb = _make_hsv_patch(0, 25, 55)
    tile, _ = BlitzBoardReader._classify_cell_hsv(bomb)
    assert tile == BOMB

    # Portal: rainbow swirl (4 distinct saturated hues)
    portal = np.zeros((24, 24, 3), dtype=np.uint8)
    portal[:12, :12] = (176, 200, 200)  # Red
    portal[:12, 12:] = (111, 200, 200)  # Blue
    portal[12:, :12] = (53, 200, 200)  # Green
    portal[12:, 12:] = (142, 200, 200)  # Purple
    tile, _ = BlitzBoardReader._classify_cell_hsv(portal)
    assert tile == PORTAL


def _empty_board() -> list[list[int]]:
    # Fill with a match-free checkerboard pattern of alternating colors.
    pattern = [RED, GREEN, BLUE, YELLOW, PURPLE, CYAN]
    return [[pattern[(r * 2 + c) % len(pattern)] for c in range(BOARD_SIDE)] for r in range(BOARD_SIDE)]


def test_solver_prefers_portal_creation_over_regular_match3() -> None:
    g = _empty_board()
    # Row 0: 5-in-a-line Portal setup: R R . R R with R below at (1, 2)
    g[0][0], g[0][1], g[0][2], g[0][3], g[0][4] = RED, RED, BLUE, RED, RED
    g[1][2] = RED
    # Row 6: ordinary 3-match setup
    g[6][5], g[6][6], g[6][7] = YELLOW, YELLOW, GREEN
    g[7][7] = YELLOW

    best = choose_best_blitz_move(g)
    assert best is not None
    assert (best.r1, best.c1, best.r2, best.c2) == (0, 2, 1, 2)
    assert best.spawns_special == PORTAL


def test_solver_prefers_special_combo_over_everything() -> None:
    g = _empty_board()
    g[3][3] = PORTAL
    g[3][4] = BOMB
    # Also put a 5-line Portal setup elsewhere
    g[0][0], g[0][1], g[0][2], g[0][3], g[0][4] = RED, RED, BLUE, RED, RED
    g[1][2] = RED

    best = choose_best_blitz_move(g)
    assert best is not None
    assert best.is_special_combo is True
    assert (best.r1, best.c1, best.r2, best.c2) == (3, 3, 3, 4)


def test_solver_disjoint_moves_separate_columns() -> None:
    g = _empty_board()
    # Left-side match-3 at cols 0..1
    g[2][0], g[2][1], g[3][0] = ORANGE, BLUE, ORANGE
    g[1][0] = ORANGE
    g[2][0] = BLUE
    g[2][1] = ORANGE
    # Right-side match-3 at cols 6..7
    g[5][7], g[6][7], g[7][6] = CYAN, CYAN, CYAN
    g[7][7] = RED

    picks = choose_disjoint_blitz_moves(g, max_moves=2)
    assert len(picks) == 2
    cols0 = {picks[0].c1, picks[0].c2}
    cols1 = {picks[1].c1, picks[1].c2}
    assert cols0.isdisjoint(cols1)
    assert len(rank_blitz_moves(g)) >= 2


def test_zero_gem_guard_never_taps_continue_40_on_game_over() -> None:
    clicks: list[tuple[int, int]] = []

    class _FakeCtrl:
        def click(self, x: int, y: int) -> bool:
            clicks.append((x, y))
            return True

        def screencap(self) -> np.ndarray:
            return np.zeros((1151, 720, 3), dtype=np.uint8)

    # First call: Game Over screen with Retry 1 and Continue 40; second call: Blitz Event page.
    call_idx = {"n": 0}

    def _detect(_frame: np.ndarray) -> list[OcrBox]:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return [
                OcrBox(text="Game over", score=0.98, x=200, y=930, w=320, h=30),
                OcrBox(text="Retry 1", score=0.98, x=210, y=1045, w=150, h=50),
                OcrBox(text="Continue 40", score=0.98, x=420, y=1045, w=200, h=50),
            ]
        return [
            OcrBox(text="Backpack Blitz", score=0.98, x=80, y=100, w=240, h=40),
            OcrBox(text="Rewards", score=0.98, x=100, y=980, w=160, h=40),
        ]

    frame = np.zeros((1151, 720, 3), dtype=np.uint8)
    _dismiss_blitz_end_safely(_FakeCtrl(), _detect, frame, delay_s=0.0)
    assert len(clicks) == 1
    cx, cy = clicks[0]
    # Must tap bottom-left Back arrow (x < 0.15*720), NEVER Continue 40 (x > 0.54*720)!
    assert cx < 100 and cy > 1000


def test_hud_and_score_parsers() -> None:
    fw, fh = 720, 1151
    boxes = [
        OcrBox(text="46", score=0.99, x=400, y=18, w=30, h=26),
        OcrBox(text="453", score=0.99, x=495, y=18, w=50, h=26),
        OcrBox(text="29063", score=0.99, x=600, y=18, w=75, h=26),
        OcrBox(text="10000", score=0.99, x=210, y=430, w=55, h=25),  # milestone on left
        OcrBox(text="245600", score=0.99, x=330, y=340, w=65, h=25),  # yellow score tag
    ]
    tkt, gems = _parse_hud_tickets_and_gems(boxes, fh, fw)
    assert tkt == 46 and gems == 453
    assert _parse_blitz_cumulative_score(boxes, fh, fw) == 245600

    go_boxes = [
        OcrBox(text="Score", score=0.99, x=310, y=355, w=95, h=30),
        OcrBox(text="128450", score=0.99, x=330, y=415, w=110, h=35),
    ]
    assert _parse_game_over_score(go_boxes, fh, fw) == 128450


def test_is_board_active_distinguishes_bright_vs_dimmed() -> None:
    # Build synthetic bright 8x8 frame with vibrant saturated gems vs dimmed Game Over copy.
    frame = np.full((864, 544, 3), 40, dtype=np.uint8)
    gold_bgr = cv2.cvtColor(np.uint8([[[20, 160, 200]]]), cv2.COLOR_HSV2BGR)[0, 0]
    gem_bgr = cv2.cvtColor(np.uint8([[[111, 195, 190]]]), cv2.COLOR_HSV2BGR)[0, 0]
    frame[170:674, 16:520] = gold_bgr
    frame[181:664, 25:510] = gem_bgr
    reader = BlitzBoardReader()
    assert reader.is_board_active(frame) is True
    dimmed = (frame.astype(np.float32) * 0.30).astype(np.uint8)
    assert reader.is_board_active(dimmed) is False
