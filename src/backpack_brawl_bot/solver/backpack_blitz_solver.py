"""Fast 8x8 board vision and match-3/power-up solver for Backpack Brawl's Backpack Blitz event."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

BOARD_SIDE = 8

EMPTY = 0
RED = 1
GREEN = 2
YELLOW = 3
PURPLE = 4
BLUE = 5
CYAN = 6
ORANGE = 7
ROCKET = 8
BOMB = 9
PORTAL = 10

TILE_NAMES: dict[int, str] = {
    EMPTY: ".",
    RED: "R",
    GREEN: "G",
    YELLOW: "Y",
    PURPLE: "P",
    BLUE: "B",
    CYAN: "C",
    ORANGE: "O",
    ROCKET: "K",
    BOMB: "M",
    PORTAL: "W",
}

# Calibrated inner 8x8 board fractions measured on native Tab S8+ 1752x2800 (v8.1.0).
DEFAULT_BOARD_FRACS: tuple[float, float, float, float] = (0.0451, 0.9401, 0.2089, 0.7696)


def is_regular_gem(tile: int) -> bool:
    return RED <= tile <= ORANGE


def is_special(tile: int) -> bool:
    return ROCKET <= tile <= PORTAL


@dataclass(frozen=True)
class BlitzBoardGeometry:
    """Pixel geometry of the 8x8 Backpack Blitz board inside a captured frame."""

    x0: float
    y0: float
    x1: float
    y1: float
    frame_w: int
    frame_h: int

    @property
    def cell_w(self) -> float:
        return (self.x1 - self.x0) / BOARD_SIDE

    @property
    def cell_h(self) -> float:
        return (self.y1 - self.y0) / BOARD_SIDE

    def cell_center(self, row: int, col: int) -> tuple[float, float]:
        return (
            self.x0 + (col + 0.5) * self.cell_w,
            self.y0 + (row + 0.5) * self.cell_h,
        )

    def cell_center_device(
        self, row: int, col: int, device_w: int, device_h: int
    ) -> tuple[int, int]:
        cx, cy = self.cell_center(row, col)
        return (
            round(cx * device_w / self.frame_w),
            round(cy * device_h / self.frame_h),
        )


@dataclass(frozen=True)
class BlitzBoardRead:
    """Recognized 8x8 grid with per-cell confidence and geometry."""

    grid: list[list[int]]
    geometry: BlitzBoardGeometry
    known_cells: int
    mean_confidence: float
    board_active: bool


@dataclass(frozen=True)
class BlitzMove:
    """Candidate adjacent swap on the 8x8 Backpack Blitz board."""

    r1: int
    c1: int
    r2: int
    c2: int
    score: float
    cleared: int
    cascades: int
    spawns_special: int = 0
    is_special_combo: bool = False
    reason: str = ""


class BlitzBoardReader:
    """OpenCV HSV reader for the 8x8 Backpack Blitz board (7 gem colors + Rocket/Bomb/Portal)."""

    def __init__(
        self,
        fallback_fracs: tuple[float, float, float, float] = DEFAULT_BOARD_FRACS,
    ) -> None:
        self._fallback_fracs = fallback_fracs
        self._cached_geom: BlitzBoardGeometry | None = None

    def detect_geometry(self, frame: np.ndarray) -> BlitzBoardGeometry:
        """Locate the inner 8x8 grid inside the bright gold wooden board border."""
        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Bright gold outer frame (V>=145 excludes the darker V~83 brown checkerboard tiles).
        gold = (
            (hsv[:, :, 0] >= 12)
            & (hsv[:, :, 0] <= 34)
            & (hsv[:, :, 1] >= 80)
            & (hsv[:, :, 2] >= 145)
        )

        # Search tightly around the outer frame bands so interior yellow gems never interfere.
        y_top_lo, y_top_hi = int(fh * 0.17), int(fh * 0.24)
        y_bot_lo, y_bot_hi = int(fh * 0.75), int(fh * 0.82)
        top_ys = np.where(gold[y_top_lo:y_top_hi, :].mean(axis=1) > 0.78)[0] + y_top_lo
        bot_ys = np.where(gold[y_bot_lo:y_bot_hi, :].mean(axis=1) > 0.78)[0] + y_bot_lo

        if top_ys.size > 0 and bot_ys.size > 0:
            y0 = float(top_ys[-1] + 1)
            y1 = float(bot_ys[0] - 1)
            col_gold = gold[int(y0) : int(y1), :].mean(axis=0)
            x_left_hi = int(fw * 0.08)
            x_right_lo = int(fw * 0.92)
            left_xs = np.where(col_gold[:x_left_hi] > 0.78)[0]
            right_xs = np.where(col_gold[x_right_lo:] > 0.78)[0] + x_right_lo
            if left_xs.size > 0 and right_xs.size > 0:
                x0 = float(left_xs[-1] + 1)
                x1 = float(right_xs[0] - 1)
                bw = x1 - x0
                bh = y1 - y0
                if bw >= fw * 0.70 and bh > 0 and 0.94 <= (bw / bh) <= 1.06:
                    geom = BlitzBoardGeometry(x0, y0, x1, y1, fw, fh)
                    self._cached_geom = geom
                    return geom

        if (
            self._cached_geom is not None
            and self._cached_geom.frame_w == fw
            and self._cached_geom.frame_h == fh
        ):
            return self._cached_geom

        fx0, fx1, fy0, fy1 = self._fallback_fracs
        return BlitzBoardGeometry(fx0 * fw, fy0 * fh, fx1 * fw, fy1 * fh, fw, fh)

    def is_board_active(self, frame: np.ndarray, geom: BlitzBoardGeometry | None = None) -> bool:
        """True when the un-dimmed 8x8 Blitz board is visible and playable (False on menus/Game Over).

        Live boards have interior brightness ~100 and saturation fraction ~0.97;
        Game Over dims brightness to ~32, while Event/Leaderboard menus have sat_frac ~0.25.
        Immune to x10 edge fire flames and the final 5-second red countdown vignette.
        """
        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        g = geom or self.detect_geometry(frame)
        x0, y0 = max(0, int(g.x0)), max(0, int(g.y0))
        x1, y1 = min(fw, int(g.x1)), min(fh, int(g.y1))
        if x1 <= x0 or y1 <= y0:
            return False
        board_patch = frame[y0:y1, x0:x1]
        small = cv2.resize(board_patch, (64, 64), interpolation=cv2.INTER_AREA)
        if float(small.mean()) < 55.0:
            return False
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        sat_frac = float((hsv[:, :, 1] >= 100).mean())
        return sat_frac >= 0.55

    @staticmethod
    def _classify_cell_hsv(patch_hsv: np.ndarray) -> tuple[int, float]:
        """Classify a single cell's center HSV patch into tile ID and confidence."""
        if patch_hsv.size == 0:
            return EMPTY, 0.0
        h = patch_hsv[:, :, 0]
        s = patch_hsv[:, :, 1]
        v = patch_hsv[:, :, 2]
        n_px = int(h.size)

        # Dark charcoal pixels indicate a Bomb power-up.
        dark_neutral_frac = float(((s <= 78) & (v >= 16) & (v <= 115)).mean())

        sat_mask = (s >= 82) & (v >= 85)
        sat_h = h[sat_mask]
        sat_s = s[sat_mask]
        sat_v = v[sat_mask]
        classified = int(sat_h.size)

        if classified == 0:
            if dark_neutral_frac >= 0.28:
                return BOMB, 0.72
            return EMPTY, 0.0

        # OpenCV hue ranges (0..179) verified against live 8.1.0 Backpack Blitz captures.
        # Real Orange triangle gems have S~230, V~240; explosion fire clouds sit at S~125, V~145
        # and brown checkerboard tiles at S~160, V~83. Requiring S>=165 & V>=170 isolates real Orange.
        votes = [0] * (ORANGE + 1)
        votes[RED] = int(((sat_h <= 9) | (sat_h >= 169)).sum())
        votes[ORANGE] = int(((sat_h >= 10) & (sat_h <= 17) & (sat_s >= 165) & (sat_v >= 170)).sum())
        votes[YELLOW] = int(((sat_h >= 18) & (sat_h <= 33) & (sat_v >= 130)).sum())
        votes[GREEN] = int(((sat_h >= 35) & (sat_h <= 81)).sum())
        votes[CYAN] = int(((sat_h >= 82) & (sat_h <= 100)).sum())
        votes[BLUE] = int(((sat_h >= 101) & (sat_h <= 127)).sum())
        votes[PURPLE] = int(((sat_h >= 128) & (sat_h <= 168)).sum())

        # Also count warm mid-sat orange pixels specifically for Rocket stripe anti-aliasing.
        rocket_ora = int(((sat_h >= 10) & (sat_h <= 17) & (sat_v >= 110)).sum())

        valid_votes = sum(votes[RED : ORANGE + 1])
        denom = max(1, valid_votes)

        rocket_denom = max(1, valid_votes - votes[ORANGE] + rocket_ora)
        rocket_red = votes[RED] / rocket_denom
        rocket_warm = (rocket_ora + votes[YELLOW]) / rocket_denom
        rocket_yel = votes[YELLOW] / rocket_denom
        bright_ora_share = votes[ORANGE] / max(1, n_px)
        # Live horizontal & vertical Rockets have red + yellow/orange stripes (requires yellow>=0.04
        # and red>=0.28 so dimmed Orange gems and brown tiles never false-trigger as Rockets).
        if (
            rocket_denom >= max(16, int(n_px * 0.40))
            and rocket_red >= 0.28
            and rocket_warm >= 0.22
            and rocket_yel >= 0.04
            and bright_ora_share < 0.35
            and (rocket_red + rocket_warm) >= 0.80
        ):
            return ROCKET, float(rocket_red + rocket_warm)

        best_color = EMPTY
        best_votes = 0
        second_votes = 0
        for color in range(RED, ORANGE + 1):
            cnt = votes[color]
            if cnt > best_votes:
                second_votes = best_votes
                best_votes = cnt
                best_color = color
            elif cnt > second_votes:
                second_votes = cnt

        conf = best_votes / denom
        sat_frac = valid_votes / max(1, n_px)
        high_sat_frac = float(((s >= 140) & (v >= 120)).mean())
        s_med = float(np.median(s))
        v_med = float(np.median(v))

        # Bomb: solid dark-neutral charcoal sphere (dark>=0.40, s_med<=75 rejects floating '500' text).
        if dark_neutral_frac >= 0.40 and s_med <= 75.0 and (sat_frac * conf) < 0.35:
            return BOMB, 0.78

        min_samples = max(8, int(n_px * 0.22))
        if valid_votes >= min_samples:
            distinct = sum(
                1 for c in range(RED, ORANGE + 1) if votes[c] >= max(3, int(valid_votes * 0.10))
            )
            blue_share = votes[BLUE] / denom
            purple_share = votes[PURPLE] / denom
            cool_vortex_share = (votes[BLUE] + votes[PURPLE] + votes[CYAN]) / denom
            # Live Portal is a bright glowing Blue+Purple+Cyan rainbow vortex (B~33%, P~31%, C~24%,
            # v_med~160-185). Requiring both blue>=0.16 and purple>=0.16 rejects Blue+Green shatter
            # overlaps (P~0.06) and orange smoke clouds.
            if (
                v_med >= 150.0
                and blue_share >= 0.16
                and purple_share >= 0.16
                and cool_vortex_share >= 0.55
                and distinct >= 2
                and conf < 0.54
            ):
                return PORTAL, 0.82
            if (
                high_sat_frac >= 0.25
                and blue_share >= 0.16
                and purple_share >= 0.16
                and cool_vortex_share >= 0.40
                and ((distinct >= 3 and conf < 0.52) or (distinct >= 2 and conf < 0.36))
            ):
                return PORTAL, 0.74

        if valid_votes < min_samples or conf < 0.40:
            return EMPTY, float(conf)
        if (conf - (second_votes / denom)) < 0.10:
            return EMPTY, float(conf)

        return best_color, float(conf)

    def read_board(
        self,
        frame: np.ndarray,
        geom: BlitzBoardGeometry | None = None,
        *,
        prev_frame: np.ndarray | None = None,
        motion_threshold: float = 36.0,
    ) -> BlitzBoardRead:
        """Read all 64 cells of the Backpack Blitz 8x8 board (fast 128x128 board downsample + optional motion mask)."""
        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        g = geom or self.detect_geometry(frame)
        x0_i = max(0, int(g.x0))
        y0_i = max(0, int(g.y0))
        x1_i = min(fw, int(g.x1))
        y1_i = min(fh, int(g.y1))
        board_bgr = frame[y0_i:y1_i, x0_i:x1_i]
        # Downsample board to 128x128 (16x16 per cell -> 8x8 center patch) and reuse for active check.
        small_bgr = cv2.resize(board_bgr, (128, 128), interpolation=cv2.INTER_AREA)
        board_hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        active = bool(
            float(small_bgr.mean()) >= 55.0 and float((board_hsv[:, :, 1] >= 100).mean()) >= 0.55
        )

        # High-threshold motion mask only skips violently exploding cells, never spinning Portals/specials.
        moving_mask: np.ndarray | None = None
        if prev_frame is not None and prev_frame.shape == frame.shape:
            prev_small = cv2.resize(
                prev_frame[y0_i:y1_i, x0_i:x1_i], (128, 128), interpolation=cv2.INTER_AREA
            )
            diff = cv2.absdiff(small_bgr, prev_small)
            cell_motion = diff.reshape(BOARD_SIDE, 16, BOARD_SIDE, 16, 3).mean(axis=(1, 3, 4))
            moving_mask = cell_motion > motion_threshold

        grid = [[EMPTY] * BOARD_SIDE for _ in range(BOARD_SIDE)]
        known = 0
        conf_sum = 0.0

        for r in range(BOARD_SIDE):
            # Shift Row 7 up by 1px to avoid x10 yellow fire flames at the bottom border while keeping cell centered.
            if r == BOARD_SIDE - 1:
                py0, py1 = r * 16 + 3, r * 16 + 11
            elif r == 0:
                py0, py1 = 5, 13
            else:
                py0, py1 = r * 16 + 4, r * 16 + 12
            for c in range(BOARD_SIDE):
                px0, px1 = c * 16 + 4, c * 16 + 12
                tile, conf = self._classify_cell_hsv(board_hsv[py0:py1, px0:px1])
                if (
                    moving_mask is not None
                    and bool(moving_mask[r, c])
                    and not is_special(tile)
                ):
                    continue
                grid[r][c] = tile
                if tile != EMPTY:
                    known += 1
                    conf_sum += conf

        return BlitzBoardRead(
            grid=grid,
            geometry=g,
            known_cells=known,
            mean_confidence=(conf_sum / known) if known else 0.0,
            board_active=active,
        )


def format_board(grid: list[list[int]]) -> str:
    """Compact 8x8 ASCII board representation for logs and debugging."""
    return "\n".join(" ".join(TILE_NAMES.get(v, "?") for v in row) for row in grid)


def _quick_has_match_at(grid: list[list[int]], r: int, c: int) -> bool:
    """O(1) check whether cell (r, c) participates in a 3+ horizontal or vertical match."""
    color = grid[r][c]
    if not is_regular_gem(color):
        return False
    # Horizontal run length through (r, c)
    h_len = 1
    cc = c - 1
    while cc >= 0 and grid[r][cc] == color:
        h_len += 1
        cc -= 1
    cc = c + 1
    while cc < BOARD_SIDE and grid[r][cc] == color:
        h_len += 1
        cc += 1
    if h_len >= 3:
        return True
    # Vertical run length through (r, c)
    v_len = 1
    rr = r - 1
    while rr >= 0 and grid[rr][c] == color:
        v_len += 1
        rr -= 1
    rr = r + 1
    while rr < BOARD_SIDE and grid[rr][c] == color:
        v_len += 1
        rr += 1
    return v_len >= 3


def _find_match_groups(
    grid: list[list[int]],
) -> tuple[set[tuple[int, int]], list[tuple[tuple[int, int], int]]]:
    """Find all matched cells and spawned power-ups (Rocket, Bomb, Portal)."""
    h_runs: list[tuple[int, int, int, int]] = []  # (color, row, c_start, length)
    v_runs: list[tuple[int, int, int, int]] = []  # (color, col, r_start, length)

    for r in range(BOARD_SIDE):
        c = 0
        while c < BOARD_SIDE:
            color = grid[r][c]
            if not is_regular_gem(color):
                c += 1
                continue
            end = c + 1
            while end < BOARD_SIDE and grid[r][end] == color:
                end += 1
            if end - c >= 3:
                h_runs.append((color, r, c, end - c))
            c = end

    for c in range(BOARD_SIDE):
        r = 0
        while r < BOARD_SIDE:
            color = grid[r][c]
            if not is_regular_gem(color):
                r += 1
                continue
            end = r + 1
            while end < BOARD_SIDE and grid[end][c] == color:
                end += 1
            if end - r >= 3:
                v_runs.append((color, c, r, end - r))
            r = end

    if not h_runs and not v_runs:
        return set(), []

    matched: set[tuple[int, int]] = set()
    h_sets: list[tuple[int, set[tuple[int, int]], int]] = []
    for color, r, c0, length in h_runs:
        cells = {(r, c) for c in range(c0, c0 + length)}
        matched.update(cells)
        h_sets.append((color, cells, length))

    v_sets: list[tuple[int, set[tuple[int, int]], int]] = []
    for color, c, r0, length in v_runs:
        cells = {(r, c) for r in range(r0, r0 + length)}
        matched.update(cells)
        v_sets.append((color, cells, length))

    spawns: list[tuple[tuple[int, int], int]] = []
    used_h: set[int] = set()
    used_v: set[int] = set()

    # Check intersecting same-color H+V runs first (L/T shapes -> Bomb; 5+ straight -> Portal).
    for hi, (hc, hcells, hlen) in enumerate(h_sets):
        for vi, (vc, vcells, vlen) in enumerate(v_sets):
            if hc != vc:
                continue
            inter = hcells & vcells
            if inter:
                pivot = next(iter(inter))
                used_h.add(hi)
                used_v.add(vi)
                if max(hlen, vlen) >= 5:
                    spawns.append((pivot, PORTAL))
                else:
                    spawns.append((pivot, BOMB))

    # Remaining independent horizontal runs
    for hi, (_hc, hcells, hlen) in enumerate(h_sets):
        if hi in used_h:
            continue
        if hlen >= 5:
            spawns.append((sorted(hcells)[hlen // 2], PORTAL))
        elif hlen == 4:
            spawns.append((sorted(hcells)[1], ROCKET))

    # Remaining independent vertical runs
    for vi, (_vc, vcells, vlen) in enumerate(v_sets):
        if vi in used_v:
            continue
        if vlen >= 5:
            spawns.append((sorted(vcells)[vlen // 2], PORTAL))
        elif vlen == 4:
            spawns.append((sorted(vcells)[1], ROCKET))

    return matched, spawns


def _expand_special_blasts(
    grid: list[list[int]], initial_cleared: set[tuple[int, int]]
) -> set[tuple[int, int]]:
    """Chain-detonate any Rocket/Bomb/Portal cells caught inside a clear set."""
    cleared = set(initial_cleared)
    queue = [pos for pos in cleared if is_special(grid[pos[0]][pos[1]])]
    detonated: set[tuple[int, int]] = set()

    while queue:
        r, c = queue.pop()
        if (r, c) in detonated:
            continue
        detonated.add((r, c))
        tile = grid[r][c]
        new_cells: list[tuple[int, int]] = []
        if tile == ROCKET:
            # Rocket clears either its full row or full column; model expected cross contribution
            # by clearing the row (8 cells) for chain simulation.
            new_cells.extend((r, cc) for cc in range(BOARD_SIDE))
        elif tile == BOMB:
            for rr in range(max(0, r - 1), min(BOARD_SIDE, r + 2)):
                for cc in range(max(0, c - 1), min(BOARD_SIDE, c + 2)):
                    new_cells.append((rr, cc))
        elif tile == PORTAL:
            # Detonating a portal clears the most abundant regular color on the board.
            counts: dict[int, int] = {}
            for rr in range(BOARD_SIDE):
                for cc in range(BOARD_SIDE):
                    v = grid[rr][cc]
                    if is_regular_gem(v):
                        counts[v] = counts.get(v, 0) + 1
            if counts:
                best_col = max(counts, key=lambda k: counts[k])
                for rr in range(BOARD_SIDE):
                    for cc in range(BOARD_SIDE):
                        if grid[rr][cc] == best_col:
                            new_cells.append((rr, cc))
        for pos in new_cells:
            if pos not in cleared:
                cleared.add(pos)
                if is_special(grid[pos[0]][pos[1]]) and pos not in detonated:
                    queue.append(pos)
    return cleared


def _apply_gravity(grid: list[list[int]]) -> None:
    """Drop non-empty tiles downward in-place; newly exposed top cells become EMPTY."""
    for c in range(BOARD_SIDE):
        write_r = BOARD_SIDE - 1
        for r in range(BOARD_SIDE - 1, -1, -1):
            val = grid[r][c]
            if val != EMPTY:
                grid[write_r][c] = val
                write_r -= 1
        while write_r >= 0:
            grid[write_r][c] = EMPTY
            write_r -= 1


def _simulate_cascades(grid: list[list[int]], max_steps: int = 4) -> tuple[int, float, int]:
    """Resolve deterministic post-gravity cascades on known tiles."""
    extra_cleared = 0
    extra_score = 0.0
    cascades = 0
    for step in range(1, max_steps + 1):
        matched, spawns = _find_match_groups(grid)
        if not matched:
            break
        cascades += 1
        cleared = _expand_special_blasts(grid, matched)
        mult = 1.0 + 0.55 * step
        extra_cleared += len(cleared)
        extra_score += len(cleared) * 55.0 * mult
        for _, sp in spawns:
            extra_score += (1200.0 if sp == PORTAL else 700.0 if sp == BOMB else 400.0) * mult
        for rr, cc in cleared:
            grid[rr][cc] = EMPTY
        for (sr, sc), sp in spawns:
            grid[sr][sc] = sp
        _apply_gravity(grid)
    return extra_cleared, extra_score, cascades


def _count_adj_special_pairs(g_state: list[list[int]]) -> tuple[int, int]:
    """Count adjacent (portal+special, other special+special) pairs on the board."""
    portal_pairs = 0
    other_pairs = 0
    for rr in range(BOARD_SIDE):
        row = g_state[rr]
        for cc in range(BOARD_SIDE):
            v = row[cc]
            if not is_special(v):
                continue
            if cc + 1 < BOARD_SIDE and is_special(row[cc + 1]):
                if v == PORTAL or row[cc + 1] == PORTAL:
                    portal_pairs += 1
                else:
                    other_pairs += 1
            if rr + 1 < BOARD_SIDE and is_special(g_state[rr + 1][cc]):
                if v == PORTAL or g_state[rr + 1][cc] == PORTAL:
                    portal_pairs += 1
                else:
                    other_pairs += 1
    return portal_pairs, other_pairs


def _expected_refill_match_bonus(grid: list[list[int]], n_colors: int = 7) -> float:
    """Closed-form expected unique cells joining a first-refill match under uniform 1/N refills."""
    inv_n = 1.0 / max(5, n_colors)

    def _p(val: int, color: int) -> float:
        return inv_n if val == EMPTY else (1.0 if val == color else 0.0)

    def _line(l2: float, l1: float, r1: float, r2: float) -> float:
        return l1 * r1 + l1 * (1.0 - r1) * l2 + (1.0 - l1) * r1 * r2

    # Only evaluate cells in or adjacent to columns that actually have EMPTY refill slots.
    empty_cols = {c for c in range(BOARD_SIDE) if grid[0][c] == EMPTY}
    if not empty_cols:
        return 0.0

    expected = 0.0
    for r in range(BOARD_SIDE):
        row = grid[r]
        for c in range(BOARD_SIDE):
            # Skip cells completely unaffected by refills
            if c not in empty_cols and (c - 1) not in empty_cols and (c + 1) not in empty_cols:
                continue
            tile = row[c]
            if tile != EMPTY and not is_regular_gem(tile):
                continue
            if tile == EMPTY:
                # Average over the N colors for a freshly refilled cell
                c_start, c_end, p_self = RED, RED + n_colors - 1, inv_n
            else:
                c_start, c_end, p_self = tile, tile, 1.0
            for color in range(c_start, c_end + 1):
                h = _line(
                    _p(row[c - 2], color) if c >= 2 else 0.0,
                    _p(row[c - 1], color) if c >= 1 else 0.0,
                    _p(row[c + 1], color) if c + 1 < BOARD_SIDE else 0.0,
                    _p(row[c + 2], color) if c + 2 < BOARD_SIDE else 0.0,
                )
                v = _line(
                    _p(grid[r - 2][c], color) if r >= 2 else 0.0,
                    _p(grid[r - 1][c], color) if r >= 1 else 0.0,
                    _p(grid[r + 1][c], color) if r + 1 < BOARD_SIDE else 0.0,
                    _p(grid[r + 2][c], color) if r + 2 < BOARD_SIDE else 0.0,
                )
                expected += p_self * (h + v - h * v)
    return expected * 95.0


def _score_swap(
    grid: list[list[int]],
    r1: int,
    c1: int,
    r2: int,
    c2: int,
    *,
    has_specials: bool = True,
    before_special_pairs: tuple[int, int] | None = None,
) -> BlitzMove | None:
    """Evaluate swapping adjacent cells (r1, c1) and (r2, c2)."""
    t1 = grid[r1][c1]
    t2 = grid[r2][c2]
    if t1 == EMPTY or t2 == EMPTY:
        return None
    if t1 == t2 and is_regular_gem(t1):
        return None

    # 1. Special + Special combos (highest priority in Backpack Blitz!).
    if is_special(t1) and is_special(t2):
        sim = [row[:] for row in grid]
        pair = {t1, t2}
        cleared: set[tuple[int, int]] = set()
        if t1 == PORTAL and t2 == PORTAL:
            cleared = {(r, c) for r in range(BOARD_SIDE) for c in range(BOARD_SIDE)}
            base_score = 12000.0
            reason = "portal+portal"
        elif PORTAL in pair and (BOMB in pair or ROCKET in pair):
            counts: dict[int, int] = {}
            for r in range(BOARD_SIDE):
                for c in range(BOARD_SIDE):
                    v = sim[r][c]
                    if is_regular_gem(v):
                        counts[v] = counts.get(v, 0) + 1
            top_cnt = max(counts.values()) if counts else 8
            base_score = 8500.0 + top_cnt * 280.0
            cleared = {(r1, c1), (r2, c2)}
            reason = "portal+special"
        elif BOMB in pair and ROCKET in pair:
            for r in range(max(0, r2 - 1), min(BOARD_SIDE, r2 + 2)):
                for c in range(BOARD_SIDE):
                    cleared.add((r, c))
            for c in range(max(0, c2 - 1), min(BOARD_SIDE, c2 + 2)):
                for r in range(BOARD_SIDE):
                    cleared.add((r, c))
            cleared = _expand_special_blasts(sim, cleared)
            base_score = 5200.0 + len(cleared) * 90.0
            reason = "bomb+rocket"
        elif t1 == BOMB and t2 == BOMB:
            for r in range(max(0, r2 - 2), min(BOARD_SIDE, r2 + 3)):
                for c in range(max(0, c2 - 2), min(BOARD_SIDE, c2 + 3)):
                    cleared.add((r, c))
            cleared = _expand_special_blasts(sim, cleared)
            base_score = 4600.0 + len(cleared) * 90.0
            reason = "bomb+bomb"
        else:  # ROCKET + ROCKET
            for c in range(BOARD_SIDE):
                cleared.add((r2, c))
            for r in range(BOARD_SIDE):
                cleared.add((r, c2))
            cleared = _expand_special_blasts(sim, cleared)
            base_score = 3600.0 + len(cleared) * 80.0
            reason = "rocket+rocket"

        for rr, cc in cleared:
            sim[rr][cc] = EMPTY
        _apply_gravity(sim)
        ec, es, cas = _simulate_cascades(sim)
        return BlitzMove(
            r1=r1,
            c1=c1,
            r2=r2,
            c2=c2,
            score=base_score + es,
            cleared=len(cleared) + ec,
            cascades=cas,
            is_special_combo=True,
            reason=reason,
        )

    # 2. Portal + Regular Gem -> clears all gems of that color!
    if t1 == PORTAL or t2 == PORTAL:
        target_color = t2 if t1 == PORTAL else t1
        if not is_regular_gem(target_color):
            return None
        sim = [row[:] for row in grid]
        cleared = {(r1, c1), (r2, c2)}
        for r in range(BOARD_SIDE):
            for c in range(BOARD_SIDE):
                if sim[r][c] == target_color:
                    cleared.add((r, c))
        cleared = _expand_special_blasts(sim, cleared)
        for rr, cc in cleared:
            sim[rr][cc] = EMPTY
        _apply_gravity(sim)
        ec, es, cas = _simulate_cascades(sim)
        score = 2800.0 + len(cleared) * 240.0 + es
        return BlitzMove(
            r1=r1,
            c1=c1,
            r2=r2,
            c2=c2,
            score=score,
            cleared=len(cleared) + ec,
            cascades=cas,
            is_special_combo=True,
            reason=f"portal+{TILE_NAMES.get(target_color, '?')}",
        )

    # 3. Single Rocket or Bomb swapped with an adjacent regular gem.
    if is_special(t1) or is_special(t2):
        sim = [row[:] for row in grid]
        sim[r1][c1], sim[r2][c2] = sim[r2][c2], sim[r1][c1]
        sp_pos = (r2, c2) if is_special(t1) else (r1, c1)
        sp_type = t1 if is_special(t1) else t2
        cleared: set[tuple[int, int]] = {sp_pos}
        if sp_type == ROCKET:
            sr, sc = sp_pos
            # Average row vs column value by picking the higher-density axis (chain specials).
            row_cells = {(sr, cc) for cc in range(BOARD_SIDE)}
            col_cells = {(rr, sc) for rr in range(BOARD_SIDE)}
            row_exp = _expand_special_blasts(sim, row_cells)
            col_exp = _expand_special_blasts(sim, col_cells)
            cleared = row_exp if len(row_exp) >= len(col_exp) else col_exp
            base_bonus = 620.0
            reason = "rocket"
        else:  # BOMB
            sr, sc = sp_pos
            bomb_cells = {
                (rr, cc)
                for rr in range(max(0, sr - 1), min(BOARD_SIDE, sr + 2))
                for cc in range(max(0, sc - 1), min(BOARD_SIDE, sc + 2))
            }
            cleared = _expand_special_blasts(sim, bomb_cells)
            base_bonus = 820.0
            reason = "bomb"

        # Also check if the swapped regular gem formed a match!
        matched, spawns = _find_match_groups(sim)
        if matched:
            cleared.update(_expand_special_blasts(sim, matched))
        for rr, cc in cleared:
            sim[rr][cc] = EMPTY
        for (mr, mc), sp in spawns:
            sim[mr][mc] = sp
        _apply_gravity(sim)
        ec, es, cas = _simulate_cascades(sim)
        spawn_val = sum(1600.0 if sp == PORTAL else 950.0 if sp == BOMB else 550.0 for _, sp in spawns)
        return BlitzMove(
            r1=r1,
            c1=c1,
            r2=r2,
            c2=c2,
            score=base_bonus + len(cleared) * 75.0 + spawn_val + es,
            cleared=len(cleared) + ec,
            cascades=cas,
            spawns_special=max((sp for _, sp in spawns), default=0),
            is_special_combo=False,
            reason=reason,
        )

    # 4. Regular gem swap: fast O(1) pre-filter before full board simulation.
    grid[r1][c1], grid[r2][c2] = t2, t1
    has_match = _quick_has_match_at(grid, r1, c1) or _quick_has_match_at(grid, r2, c2)
    grid[r1][c1], grid[r2][c2] = t1, t2
    if not has_match:
        return None

    sim = [row[:] for row in grid]
    sim[r1][c1], sim[r2][c2] = t2, t1
    matched, spawns = _find_match_groups(sim)
    if not matched:
        return None

    cleared = _expand_special_blasts(sim, matched)
    avg_row = sum(r for r, _ in cleared) / max(1, len(cleared))

    for rr, cc in cleared:
        sim[rr][cc] = EMPTY
    for (sr, sc), sp in spawns:
        sim[sr][sc] = sp
    _apply_gravity(sim)
    ec, es, cas = _simulate_cascades(sim)

    spawn_val = 0.0
    best_spawn = 0
    for (sr, sc), sp in spawns:
        best_spawn = max(best_spawn, sp)
        if sp == PORTAL:
            spawn_val += 3600.0
        elif sp == BOMB:
            spawn_val += 2100.0
        elif sp == ROCKET:
            spawn_val += 1300.0
        # Huge bonus if spawning a special right next to an existing special (sets up 50k+ combos)!
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = sr + dr, sc + dc
            if 0 <= nr < BOARD_SIDE and 0 <= nc < BOARD_SIDE and is_special(sim[nr][nc]):
                spawn_val += 1800.0 if (sp == PORTAL or sim[nr][nc] == PORTAL) else 800.0
                break

    # Bonus ONLY when this swap newly creates an adjacent special pair (sets up Portal+Bomb/Rocket!).
    combo_setup_bonus = 0.0
    if has_specials or spawns:
        before_p, before_o = (
            before_special_pairs
            if before_special_pairs is not None
            else _count_adj_special_pairs(grid)
        )
        after_p, after_o = _count_adj_special_pairs(sim)
        if after_p > before_p:
            combo_setup_bonus = 6500.0
        elif after_o > before_o:
            combo_setup_bonus = 1800.0

    distinct_cols = len({c for _, c in cleared})
    score = (
        len(cleared) * 60.0
        + spawn_val
        + combo_setup_bonus
        + es
        + avg_row * 22.0
        + distinct_cols * 35.0
    )
    reason = (
        "make_portal"
        if best_spawn == PORTAL
        else "make_bomb"
        if best_spawn == BOMB
        else "make_rocket"
        if best_spawn == ROCKET
        else f"match_{len(cleared)}"
    )
    return BlitzMove(
        r1=r1,
        c1=c1,
        r2=r2,
        c2=c2,
        score=score,
        cleared=len(cleared) + ec,
        cascades=cas,
        spawns_special=best_spawn,
        is_special_combo=False,
        reason=reason,
    )


def rank_blitz_moves(grid: list[list[int]]) -> list[BlitzMove]:
    """Evaluate and rank all legal adjacent swaps on the 8x8 board (best first)."""
    has_spec = any(is_special(v) for row in grid for v in row)
    before_pairs = _count_adj_special_pairs(grid) if has_spec else (0, 0)
    moves: list[BlitzMove] = []
    for r in range(BOARD_SIDE):
        for c in range(BOARD_SIDE):
            if c + 1 < BOARD_SIDE:
                mv = _score_swap(
                    grid, r, c, r, c + 1, has_specials=has_spec, before_special_pairs=before_pairs
                )
                if mv is not None:
                    moves.append(mv)
            if r + 1 < BOARD_SIDE:
                mv = _score_swap(
                    grid, r, c, r + 1, c, has_specials=has_spec, before_special_pairs=before_pairs
                )
                if mv is not None:
                    moves.append(mv)
    moves.sort(key=lambda m: (m.score, m.cleared, m.cascades), reverse=True)
    # Only compute exact refill-cascade EV on the top 4 regular matches to keep solve < 2.5ms.
    if len(moves) >= 2 and not moves[0].is_special_combo and moves[0].spawns_special == 0:
        top_k = min(4, len(moves))
        rescored: list[BlitzMove] = []
        for mv in moves[:top_k]:
            sim = [row[:] for row in grid]
            sim[mv.r1][mv.c1], sim[mv.r2][mv.c2] = sim[mv.r2][mv.c2], sim[mv.r1][mv.c1]
            matched, _spawns = _find_match_groups(sim)
            for rr, cc in matched:
                sim[rr][cc] = EMPTY
            _apply_gravity(sim)
            bonus = _expected_refill_match_bonus(sim)
            rescored.append(
                BlitzMove(
                    r1=mv.r1,
                    c1=mv.c1,
                    r2=mv.r2,
                    c2=mv.c2,
                    score=mv.score + bonus,
                    cleared=mv.cleared,
                    cascades=mv.cascades,
                    spawns_special=mv.spawns_special,
                    is_special_combo=mv.is_special_combo,
                    reason=mv.reason,
                )
            )
        rescored.sort(key=lambda m: (m.score, m.cleared, m.cascades), reverse=True)
        moves[:top_k] = rescored
    return moves


def choose_best_blitz_move(grid: list[list[int]]) -> BlitzMove | None:
    """Return the highest-scoring legal adjacent swap, or None if no moves exist."""
    ranked = rank_blitz_moves(grid)
    return ranked[0] if ranked else None


def choose_disjoint_blitz_moves(grid: list[list[int]], max_moves: int = 3) -> list[BlitzMove]:
    """Select up to `max_moves` non-conflicting moves safe to fire back-to-back in one frame.

    Two moves conflict if the second uses a cell in the same column at or above the first move's
    lowest disturbed row (since gravity drops tiles down those columns) or touches a neighbor cell.
    """
    ranked = rank_blitz_moves(grid)
    if not ranked:
        return []
    picked: list[BlitzMove] = []
    # Map col -> lowest row disturbed so far in that column (all rows <= lowest_r in that col are unstable).
    col_disturbed_max_row: dict[int, int] = {}
    used_cells: set[tuple[int, int]] = set()

    for mv in ranked:
        if mv.is_special_combo and picked:
            continue
        c_pair = ((mv.r1, mv.c1), (mv.r2, mv.c2))
        conflict = False
        for r, c in c_pair:
            if (r, c) in used_cells:
                conflict = True
                break
            if c in col_disturbed_max_row and r <= col_disturbed_max_row[c]:
                conflict = True
                break
        if conflict:
            continue

        picked.append(mv)
        if mv.is_special_combo:
            break
        max_r = max(mv.r1, mv.r2)
        for r, c in c_pair:
            used_cells.add((r, c))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                used_cells.add((r + dr, c + dc))
            col_disturbed_max_row[c] = max(col_disturbed_max_row.get(c, -1), max_r + 1)
        if len(picked) >= max_moves:
            break
    return picked
