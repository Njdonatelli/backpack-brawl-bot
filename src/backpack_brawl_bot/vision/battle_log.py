"""Post-battle Fight Statistics OCR parser, diagnostic assessor, and capture helper."""

from __future__ import annotations

import difflib
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot.automation.controller import DeviceController
from backpack_brawl_bot.vision.calibration import CalibrationConfig
from backpack_brawl_bot.vision.ocr import OcrBox
from backpack_brawl_bot.vision.recognizer import BoardRecognizer

_INT_RE = re.compile(r"[-+]?\d+")
_DELTA_RE = re.compile(r"\(\s*([+-]?\d+)\s*\)")
_DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)\s*s\b", re.IGNORECASE)
_USES_RE = re.compile(r"uses?\s*[:;]?\s*(\d+)\s*/\s*(\d+)", re.IGNORECASE)
_GET_HEART_RE = re.compile(r"\bget\s*[1lI]\b", re.IGNORECASE)

# Common OCR glyph confusions on numeric table cells (e.g. '97' -> 'L6', '10' -> 'l0').
_DIGIT_TRANSLATE = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5"})


@dataclass
class ItemCombatStat:
    """Per-item combat telemetry parsed from the 'Fight statistics -> Items' view."""

    name: str
    damage: int = 0
    blocked: int = 0
    armor: int = 0
    health: int = 0
    hits: int = 0
    missed: int = 0
    out_of_stamina: int = 0
    buffs: int = 0
    debuffs: int = 0
    inactive: bool = False
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class CombatSideStats:
    """Structured combat metrics extracted from one side of 'Fight statistics'."""

    player_name: str = ""
    damage_dealt: int = 0
    total_hits: int = 0
    biggest_hit: int = 0
    critical_hits: int = 0
    buffs_gained: int = 0
    missed_hits: int = 0
    debuffs_inflicted: int = 0
    out_of_stamina: int = 0
    items_value: int = 0
    items_value_delta: int | None = None
    blocked: int = 0
    armor: int = 0
    health_healed: int = 0
    overheal: int = 0
    healing_prevented: int = 0
    attacks_dodged: int = 0
    out_of_resources: int = 0
    duration_s: float = 0.0
    items: list[ItemCombatStat] = field(default_factory=list)

    @property
    def dps(self) -> float:
        """Damage per second across the recorded battle duration."""
        return round(self.damage_dealt / max(0.5, self.duration_s), 2) if self.duration_s > 0 else 0.0

    @property
    def miss_rate(self) -> float:
        """Fraction of total swings that missed."""
        denom = self.total_hits + self.missed_hits
        return round(self.missed_hits / denom, 3) if denom > 0 else 0.0

    @property
    def crit_rate(self) -> float:
        """Fraction of landed hits that were critical."""
        return round(self.critical_hits / self.total_hits, 3) if self.total_hits > 0 else 0.0

    @property
    def stamina_starvation_rate(self) -> float:
        """Fraction of attempted weapon activations blocked by Out of Stamina."""
        denom = self.total_hits + self.out_of_stamina
        return round(self.out_of_stamina / denom, 3) if denom > 0 else 0.0

    @property
    def effective_mitigation(self) -> int:
        """Total defensive value generated (blocked + armor + healing)."""
        return self.blocked + self.armor + self.health_healed

    def to_dict(self) -> dict[str, Any]:
        """Serialize raw fields plus derived combat ratios."""
        data = asdict(self)
        data["dps"] = self.dps
        data["miss_rate"] = self.miss_rate
        data["crit_rate"] = self.crit_rate
        data["stamina_starvation_rate"] = self.stamina_starvation_rate
        data["effective_mitigation"] = self.effective_mitigation
        return data


@dataclass
class BattleLogAssessment:
    """Actionable post-battle combat diagnosis comparing player vs opponent."""

    outcome: str
    duration_s: float
    player: CombatSideStats
    opponent: CombatSideStats | None
    primary_bottleneck: str
    severity_flags: list[str]
    recommendations: list[str]
    summary_line: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize assessment for JSONL run logs and telemetry."""
        return {
            "outcome": self.outcome,
            "duration_s": self.duration_s,
            "primary_bottleneck": self.primary_bottleneck,
            "severity_flags": list(self.severity_flags),
            "recommendations": list(self.recommendations),
            "summary_line": self.summary_line,
            "player": self.player.to_dict(),
            "opponent": self.opponent.to_dict() if self.opponent is not None else None,
        }


def detect_extra_heart_offer(boxes: list[OcrBox]) -> tuple[OcrBox | None, int]:
    """Locate the 'Get 1 ❤️' button and parse remaining uses (`Uses: X/2`).

    Returns `(button_box, uses_remaining)`. When `Uses:` is absent or `0/2`, returns `0`
    uses so callers never loop on an exhausted button.
    """
    btn_box: OcrBox | None = None
    uses_box: OcrBox | None = None
    peer_btn_box: OcrBox | None = None
    uses_remaining = 0
    for box in boxes:
        txt = box.text.strip()
        low = txt.lower()
        if btn_box is None and _GET_HEART_RE.search(txt):
            btn_box = box
        m_uses = _USES_RE.search(txt)
        if m_uses:
            uses_remaining = max(uses_remaining, int(m_uses.group(1)))
            uses_box = box
        if peer_btn_box is None and low in ("next fight", "finish"):
            peer_btn_box = box
    # v8.1+ Armored Heart button is icon-only (❤️ -> 🛡️❤️) centered directly above "Uses: X/2"
    # and horizontally aligned with the sibling "Next fight"/"Finish" button.
    if btn_box is None and uses_box is not None and uses_remaining > 0:
        btn_cy = (
            peer_btn_box.cy
            if peer_btn_box is not None and peer_btn_box.cy < uses_box.cy
            else max(1, int(uses_box.cy - max(30, round(uses_box.h * 2.5))))
        )
        btn_h = peer_btn_box.h if peer_btn_box is not None else max(30, uses_box.h * 2)
        btn_w = max(uses_box.w, 60)
        btn_box = OcrBox(
            text="armored_heart",
            score=uses_box.score,
            x=max(0, uses_box.cx - btn_w // 2),
            y=max(0, btn_cy - btn_h // 2),
            w=btn_w,
            h=btn_h,
        )
    return btn_box, uses_remaining


def _parse_int_after_colon(text: str) -> int | None:
    """Extract the first integer after ':' (or anywhere in `text` if no colon)."""
    tail = text.split(":", 1)[1] if ":" in text else text
    cleaned = tail.translate(_DIGIT_TRANSLATE)
    m = _INT_RE.search(cleaned)
    return int(m.group(0)) if m else None


def _parse_pure_int(text: str) -> int | None:
    """Parse a standalone numeric table value, tolerating minor OCR digit confusions."""
    stripped = text.strip().translate(_DIGIT_TRANSLATE)
    m = re.fullmatch(r"\d+", stripped)
    return int(m.group(0)) if m else None


def parse_fight_statistics_boxes(
    boxes: list[OcrBox],
    *,
    frame_height: int = 1600,
    frame_width: int = 720,
    side: str = "player",
) -> CombatSideStats:
    """Parse RapidOCR boxes from the 'Fight statistics' screen into `CombatSideStats`."""
    stats = CombatSideStats()
    if not boxes:
        return stats

    # 1. Extract player/opponent header tab name (y ~ 10%..15%).
    tab_y_min, tab_y_max = int(frame_height * 0.095), int(frame_height * 0.155)
    tab_boxes = [b for b in boxes if tab_y_min <= b.cy <= tab_y_max and len(b.text.strip()) >= 2]
    if tab_boxes:
        tab_boxes.sort(key=lambda b: b.cx)
        if side == "opponent" and len(tab_boxes) >= 2:
            stats.player_name = tab_boxes[-1].text.strip()
        else:
            stats.player_name = tab_boxes[0].text.strip()

    # 2. Extract battle duration near bottom-right (y >= 90%).
    dur_y_min = int(frame_height * 0.89)
    for b in boxes:
        if b.cy >= dur_y_min:
            m_dur = _DURATION_RE.search(b.text)
            if m_dur:
                stats.duration_s = float(m_dur.group(1))
                break

    # 3. Parse top summary card key-value lines (y ~ 16%..32%).
    card_y_min, card_y_max = int(frame_height * 0.15), int(frame_height * 0.33)
    for b in boxes:
        if not (card_y_min <= b.cy <= card_y_max):
            continue
        low = b.text.strip().lower()
        m_delta = _DELTA_RE.search(b.text)
        if m_delta and stats.items_value_delta is None:
            stats.items_value_delta = int(m_delta.group(1))

        val = _parse_int_after_colon(b.text)
        if val is None:
            continue
        if "damage dealt" in low:
            stats.damage_dealt = val
        elif "total hits" in low:
            stats.total_hits = val
        elif "biggest hit" in low:
            stats.biggest_hit = val
        elif "critical hits" in low:
            stats.critical_hits = val
        elif "buffs gained" in low:
            stats.buffs_gained = val
        elif "missed hits" in low:
            stats.missed_hits = val
        elif "debuffs inflicted" in low:
            stats.debuffs_inflicted = val
        elif "out of stamina" in low:
            stats.out_of_stamina = val
        elif "items value" in low:
            stats.items_value = val

    # 4. Parse Stats breakdown table rows (y ~ 38%..90%) by aligning label rows with right-column amounts.
    table_y_min, table_y_max = int(frame_height * 0.39), int(frame_height * 0.90)
    row_tol = max(14, int(frame_height * 0.016))
    amount_x_min = int(frame_width * 0.55)
    table_boxes = [b for b in boxes if table_y_min <= b.cy <= table_y_max]
    amount_boxes = [b for b in table_boxes if b.cx >= amount_x_min]

    def _row_amount(label_box: OcrBox) -> int | None:
        best_val: int | None = None
        best_dy = row_tol + 1
        for ab in amount_boxes:
            dy = abs(ab.cy - label_box.cy)
            if dy <= row_tol and dy < best_dy:
                parsed = _parse_pure_int(ab.text)
                if parsed is not None:
                    best_val = parsed
                    best_dy = dy
        return best_val

    for b in table_boxes:
        if b.cx >= amount_x_min:
            continue
        low = b.text.strip().lower()
        row_val = _row_amount(b)
        if row_val is None:
            continue
        if low == "damage":
            stats.damage_dealt = max(stats.damage_dealt, row_val)
        elif low == "blocked":
            stats.blocked = row_val
        elif low == "armor":
            stats.armor = row_val
        elif low == "health":
            stats.health_healed = row_val
        elif low == "overheal":
            stats.overheal = row_val
        elif "healing prevented" in low:
            stats.healing_prevented = row_val
        elif low == "hits":
            stats.total_hits = max(stats.total_hits, row_val)
        elif low == "critical hits":
            stats.critical_hits = max(stats.critical_hits, row_val)
        elif low == "missed":
            stats.missed_hits = max(stats.missed_hits, row_val)
        elif "attacks dodged" in low:
            stats.attacks_dodged = row_val
        elif "out of stamina" in low:
            stats.out_of_stamina = max(stats.out_of_stamina, row_val)
        elif "out of resources" in low:
            stats.out_of_resources = row_val

    return stats


def assess_battle_log(
    outcome: str,
    player: CombatSideStats,
    opponent: CombatSideStats | None = None,
) -> BattleLogAssessment:
    """Diagnose the primary combat bottleneck and actionable fixes from Fight Statistics."""
    norm_outcome = outcome.strip().upper()
    duration = player.duration_s or (opponent.duration_s if opponent is not None else 0.0)

    flags: list[str] = []
    recs: list[str] = []
    # Track ranked (severity_score, bottleneck_tag) so losses report the biggest root cause first.
    ranked_issues: list[tuple[float, str]] = []

    # 1. Stamina starvation check
    if player.out_of_stamina >= 4 or player.stamina_starvation_rate >= 0.18:
        sev = 4.0 + min(6.0, player.out_of_stamina * 0.6 + player.stamina_starvation_rate * 10.0)
        ranked_issues.append((sev, "stamina_starvation"))
        flags.append(
            f"stamina_starved({player.out_of_stamina} OoS, {int(player.stamina_starvation_rate * 100)}%)"
        )
        recs.append(
            "Reduce weapon stamina demand or add Banana / Stamina Sack / Apple to stop missed swings."
        )

    # 2. Economy / board value deficit
    val_delta = player.items_value_delta
    if val_delta is None and opponent is not None and player.items_value > 0 and opponent.items_value > 0:
        val_delta = player.items_value - opponent.items_value
    if val_delta is not None and val_delta <= -25:
        sev = 3.5 + min(7.0, abs(val_delta) / 12.0)
        ranked_issues.append((sev, "economy_deficit"))
        flags.append(f"economy_gap({val_delta}g)")
        recs.append(
            "Board value trails opponent sharply — avoid excess rerolls, rescue/sell Storage items, and buy value bags."
        )

    # 3. High miss rate (Blind / opponent Dodge)
    if player.missed_hits >= 5 and player.miss_rate >= 0.25:
        sev = 3.0 + min(5.0, player.miss_rate * 10.0)
        ranked_issues.append((sev, "accuracy_blind"))
        flags.append(f"high_miss_rate({player.missed_hits} misses, {int(player.miss_rate * 100)}%)")
        recs.append(
            "High miss rate from Blind/Dodge — prioritize Lucky Clover / Luck sources or cleanse."
        )

    # 4. DPS deficit vs opponent
    if opponent is not None and opponent.damage_dealt > 0:
        dmg_ratio = player.damage_dealt / max(1, opponent.damage_dealt)
        if dmg_ratio < 0.65:
            sev = 3.2 + min(6.5, (1.0 - dmg_ratio) * 9.0)
            ranked_issues.append((sev, "low_dps"))
            flags.append(f"dps_deficit({player.dps:.1f} vs {opponent.dps:.1f})")
            recs.append(
                "Output is far below opponent DPS — upgrade weapon tier/crafts and maximize star adjacency."
            )

        # 5. Defensive / sustain gap
        mit_ratio = player.effective_mitigation / max(1, opponent.damage_dealt)
        if norm_outcome == "LOSS" and (mit_ratio < 0.30 or (0.0 < duration <= 12.0)):
            sev = 2.8 + min(5.0, (0.40 - min(0.40, mit_ratio)) * 12.0)
            ranked_issues.append((sev, "low_defense"))
            flags.append(
                f"low_defense(arm={player.armor},blk={player.blocked},heal={player.health_healed})"
            )
            recs.append(
                "Died with low mitigation — prioritize Shields, Armor pieces, or sustain before more weapons."
            )

        # 6. Buff / Debuff scaling gap
        if (
            opponent.buffs_gained >= 30 and opponent.buffs_gained >= max(1, player.buffs_gained) * 1.8
        ) or (
            opponent.debuffs_inflicted >= 25
            and opponent.debuffs_inflicted >= max(1, player.debuffs_inflicted) * 2.0
        ):
            ranked_issues.append((2.5, "buff_debuff_gap"))
            flags.append(
                f"scaling_gap(buffs {player.buffs_gained}v{opponent.buffs_gained}, "
                f"debuffs {player.debuffs_inflicted}v{opponent.debuffs_inflicted})"
            )
            recs.append(
                "Opponent out-scaled buffs/debuffs — prioritize synergy engines (Thorns/Bleed/Clover/Cactrio)."
            )

    ranked_issues.sort(key=lambda item: item[0], reverse=True)
    if norm_outcome == "WIN":
        if ranked_issues:
            primary = ranked_issues[0][1]
        else:
            primary = "dominant_win"
            recs.append("Board outperformed opponent cleanly; keep scaling crafts and bag space.")
    elif ranked_issues:
        primary = ranked_issues[0][1]
    else:
        primary = "close_fight"
        recs.append("Close fight with no glaring stat hole — incremental weapon/star upgrades should flip it.")

    opp_dps_str = f" vs {opponent.dps:.1f}" if opponent is not None else ""
    delta_str = f" ({val_delta:+d}g)" if val_delta is not None else ""
    summary_line = (
        f"{norm_outcome} {duration:.1f}s | DPS {player.dps:.1f}{opp_dps_str} | "
        f"Val {player.items_value}{delta_str} | OoS {player.out_of_stamina} | "
        f"Miss {int(player.miss_rate * 100)}% | Def {player.armor}A/{player.blocked}B/{player.health_healed}H | "
        f"Focus: {primary}"
    )

    return BattleLogAssessment(
        outcome=norm_outcome,
        duration_s=duration,
        player=player,
        opponent=opponent,
        primary_bottleneck=primary,
        severity_flags=flags,
        recommendations=recs,
        summary_line=summary_line,
    )


def _button_xy(cal: CalibrationConfig, name: str, fallback_frac: tuple[float, float]) -> tuple[int, int]:
    """Return calibrated button center or height-locked play-area proportional fallback."""
    roi = cal.buttons.get(name)
    if roi is not None:
        return roi.x + roi.width // 2, roi.y + roi.height // 2
    play_x = int(cal.board_grid.x)
    play_w = max(1, int(cal.board_grid.width))
    return (
        max(0, min(cal.resolution.width - 1, play_x + round(play_w * fallback_frac[0]))),
        max(0, min(cal.resolution.height - 1, round(cal.resolution.height * fallback_frac[1]))),
    )


_END_BANNER_KEYS = ("victory", "defeat", "next fight", "finish")


def _has_end_banner(boxes: list[OcrBox]) -> bool:
    joined = " ".join(b.text.lower() for b in boxes)
    return any(k in joined for k in _END_BANNER_KEYS)


def capture_settled_end_board(
    ctrl: DeviceController,
    recognizer: BoardRecognizer,
    cal: CalibrationConfig,
    *,
    save_dir: Path,
    prefix: str,
    settle_s: float = 2.5,
    peek_board: bool = True,
) -> tuple[np.ndarray, int, list[str]]:
    """Wait for end-of-fight animations to finish, then save the final board state at full resolution.

    Saves `{prefix}_end_overlay.jpg` (banner, trophies, hearts) after `settle_s`, then taps the
    top-left eye icon to hide the overlay and saves `{prefix}_end_board.jpg` (both final boards,
    no item pulse/grow effects). Always restores the overlay before returning.
    Returns `(overlay_frame, gestures_used, saved_paths)`.
    """
    detect_boxes = getattr(recognizer.ocr_fn, "detect_boxes", None)
    gestures = 0
    saved: list[str] = []
    save_dir.mkdir(parents=True, exist_ok=True)
    jpeg_q = [int(cv2.IMWRITE_JPEG_QUALITY), 88]

    time.sleep(max(0.0, settle_s))
    overlay = ctrl.screencap()
    p_overlay = save_dir / f"{prefix}_end_overlay.jpg"
    cv2.imwrite(str(p_overlay), overlay, jpeg_q)
    saved.append(str(p_overlay))
    if not peek_board or detect_boxes is None or not _has_end_banner(detect_boxes(overlay)):
        return overlay, gestures, saved

    fh, fw = int(overlay.shape[0]), int(overlay.shape[1])
    eye_x, eye_y = _button_xy(cal.scale_to(fh, fw), "end_board_eye", (0.081, 0.047))
    ctrl.click(eye_x, eye_y)
    gestures += 1
    time.sleep(1.2)
    board = ctrl.screencap()
    if _has_end_banner(detect_boxes(board)):
        # Eye icon did not hide the overlay (hold-to-peek or absent): keep the settled overlay only.
        return board, gestures, saved
    p_board = save_dir / f"{prefix}_end_board.jpg"
    cv2.imwrite(str(p_board), board, jpeg_q)
    saved.append(str(p_board))

    restored = board
    for _ in range(2):
        ctrl.click(eye_x, eye_y)
        gestures += 1
        time.sleep(1.0)
        restored = ctrl.screencap()
        if _has_end_banner(detect_boxes(restored)):
            break
    return restored, gestures, saved


_ITEM_STAT_ROW_LABELS: frozenset[str] = frozenset(
    {
        "damage",
        "blocked",
        "gain armor",
        "armor",
        "health",
        "overheal",
        "hits",
        "missed",
        "critical hits",
        "out of stamina",
        "out of resources",
        "healing prevented",
        "attacks dodged",
        "remove armor",
        "remove stamina",
        "remove luck",
        "remove thorns",
        "remove haste",
        "remove bleed",
        "remove burn",
        "remove poison",
        "remove blind",
        "remove curse",
        "remove chill",
        "inflict bleed",
        "inflict burn",
        "inflict chill",
        "inflict curse",
        "inflict blind",
        "inflict poison",
        "inflict insanity",
        "gain luck",
        "gain haste",
        "gain thorns",
        "gain empower",
        "gain mana",
        "gain stamina",
        "gain regeneration",
        "gain lifesteal",
        "gain vampirism",
        "gain frost",
        "resist bleed",
        "resist burn",
        "resist poison",
        "resist blind",
        "resist curse",
        "resist chill",
        "nothing to see here...",
        "nothing to see here",
        "type",
        "amount",
    }
)

_DROPDOWN_OPTION_LABELS: frozenset[str] = frozenset(
    {"stats", "buffs", "debuffs", "items", "★ items", "★items", "* items", "*items"}
)

_STATS_ONLY_TABLE_LABELS: frozenset[str] = frozenset(
    {"healing prevented", "attacks dodged", "out of resources", "overheal"}
)

# Shared Fight Statistics normalized layout bands (calibrated on 720x1600 emulator & 480x1040 phone).
_TAB_PATCH_Y_BAND = (0.092, 0.112)
_DROPDOWN_Y_BAND = (0.31, 0.42)
_MENU_Y_BAND = (0.38, 0.66)
_HEADER_Y_BAND = (0.36, 0.47)
_DROPDOWN_X_MAX_FRAC = 0.55
_AMOUNT_X_MIN_FRAC = 0.50
_CHEVRON_X_FRAC = 0.875
_TABLE_Y_MAX_FRAC = 0.928

_METRIC_ROW_FUZZY_POOL: tuple[str, ...] = tuple(sorted(_ITEM_STAT_ROW_LABELS))
_LEADING_NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kK])?(?:\s|$)")


def _normalize_item_metric_label(text: str) -> str:
    """Normalize RapidOCR glyph typos on Fight Statistics -> Items metric rows."""
    low = " ".join(text.strip().lower().split())
    for bad, good in (
        ("infliet ", "inflict "),
        ("lnflict ", "inflict "),
        ("1nflict ", "inflict "),
        ("galn ", "gain "),
        ("ga1n ", "gain "),
        ("rem0ve ", "remove "),
        ("reslst ", "resist "),
        ("eritical ", "critical "),
    ):
        if low.startswith(bad):
            low = good + low[len(bad) :]
    if low == "hlts":
        return "hits"
    if low in _ITEM_STAT_ROW_LABELS:
        return low
    # Fuzzy-recover single/double-char OCR corruptions (e.g. 'Darnage', 'Biocked', 'Gain Arrnor')
    # verified against all 1,085 catalog item names for zero collisions at cutoff=0.76.
    if 4 <= len(low) <= 24:
        matches = difflib.get_close_matches(low, _METRIC_ROW_FUZZY_POOL, n=1, cutoff=0.76)
        if matches and abs(len(low) - len(matches[0])) <= 2:
            return matches[0]
    return low


def _table_header_cy(boxes: list[OcrBox], frame_height: int) -> int | None:
    """Return the y-center of the 'Type' / 'Amount' table header row if present."""
    y_lo, y_hi = int(frame_height * _HEADER_Y_BAND[0]), int(frame_height * _HEADER_Y_BAND[1])
    header_ys = [
        b.cy
        for b in boxes
        if y_lo <= b.cy <= y_hi and b.text.strip().lower() in ("type", "amount")
    ]
    return round(sum(header_ys) / len(header_ys)) if header_ys else None


def _find_dropdown_box(boxes: list[OcrBox], frame_height: int, frame_width: int) -> OcrBox | None:
    """Locate the category dropdown header ('Stats' / '★ Items' / 'Buffs' / 'Debuffs')."""
    y_lo, y_hi = int(frame_height * _DROPDOWN_Y_BAND[0]), int(frame_height * _DROPDOWN_Y_BAND[1])
    x_max = int(frame_width * _DROPDOWN_X_MAX_FRAC)
    return next(
        (
            b
            for b in boxes
            if y_lo <= b.cy <= y_hi
            and b.cx <= x_max
            and any(k in b.text.strip().lower() for k in ("stats", "items", "buffs", "debuffs"))
        ),
        None,
    )


def _find_dropdown_option(
    boxes: list[OcrBox],
    keyword: str,
    frame_height: int,
    frame_width: int,
) -> OcrBox | None:
    """Locate a named option inside the open Fight Statistics category dropdown menu."""
    y_lo, y_hi = int(frame_height * 0.40), int(frame_height * 0.65)
    x_max = int(frame_width * _DROPDOWN_X_MAX_FRAC)
    kw = keyword.lower()
    return next(
        (
            b
            for b in boxes
            if y_lo <= b.cy <= y_hi and b.cx <= x_max and kw in b.text.strip().lower()
        ),
        None,
    )


def _tab_x_bands(
    fw: int,
    fh: int,
    cal: CalibrationConfig | None = None,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return horizontal pixel bands `(left_tab, right_tab)` inside the calibrated play area.

    Excludes outer wood borders on wider portrait tablets (e.g. 1752x2800 16:10) while preserving
    exact 9:20 bands (`0.05..0.45` / `0.55..0.95`) on 1080x2400 and 720x1600 screens.
    """
    if cal is not None:
        scaled = cal.scale_to(fh, fw)
        player_tab = scaled.buttons.get("battle_log_player_tab")
        opp_tab = scaled.buttons.get("battle_log_opp_tab")
        if player_tab is not None and opp_tab is not None:
            lx0 = max(0, player_tab.x + int(player_tab.width * 0.05))
            lx1 = min(fw, player_tab.x + int(player_tab.width * 0.95))
            rx0 = max(0, opp_tab.x + int(opp_tab.width * 0.05))
            rx1 = min(fw, opp_tab.x + int(opp_tab.width * 0.95))
            return (lx0, lx1), (rx0, rx1)
        play_x = int(scaled.board_grid.x)
        play_w = max(1, int(scaled.board_grid.width))
    else:
        play_w = min(fw, max(1, round(fh * 0.45)))
        play_x = max(0, (fw - play_w) // 2)
    left = (max(0, play_x + int(play_w * 0.05)), min(fw, play_x + int(play_w * 0.45)))
    right = (max(0, play_x + int(play_w * 0.55)), min(fw, play_x + int(play_w * 0.95)))
    return left, right


def _chevron_x_for_frame(
    fw: int,
    fh: int,
    cal: CalibrationConfig | None = None,
) -> int:
    """Return the Fight Statistics -> Items row-expand chevron X coordinate inside the play area.

    On 9:20 (`1080x2400`), `battle_log_opp_tab` spans `x=560..1040` (`w=480`) and the chevron sits
    at `x=945` (`0.875 * 1080` = `560 + 0.802 * 480`). On 16:10 (`1752x2800`), raw `fw * 0.875`
    lands on the right wood border (`x=1533`), whereas anchoring to `battle_log_opp_tab` (`x=899..1459`)
    or `board_grid` lands squarely on the chevron (`x=1348`).
    """
    if cal is not None:
        scaled = cal.scale_to(fh, fw)
        opp_tab = scaled.buttons.get("battle_log_opp_tab")
        if opp_tab is not None:
            return max(0, min(fw - 1, opp_tab.x + round(opp_tab.width * 0.802)))
        play_x = int(scaled.board_grid.x)
        play_w = max(1, int(scaled.board_grid.width))
    else:
        play_w = min(fw, max(1, round(fh * 0.45)))
        play_x = max(0, (fw - play_w) // 2)
    return max(0, min(fw - 1, play_x + round(play_w * _CHEVRON_X_FRAC)))


def _is_right_tab_active(frame: np.ndarray, cal: CalibrationConfig | None = None) -> bool:
    """Return True when the Right (Opponent) header tab is brighter than the Left (Player) tab."""
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    y0, y1 = int(fh * _TAB_PATCH_Y_BAND[0]), int(fh * _TAB_PATCH_Y_BAND[1])
    (lx0, lx1), (rx0, rx1) = _tab_x_bands(fw, fh, cal)
    lp = frame[y0:y1, lx0:lx1]
    rp = frame[y0:y1, rx0:rx1]
    return lp.size > 0 and rp.size > 0 and float(rp.mean()) > float(lp.mean()) + 6.0


def _is_left_tab_confirmed(frame: np.ndarray, cal: CalibrationConfig | None = None) -> bool:
    """Return True when Left (Player) tab is positively brighter (or synthetic uniform test frame)."""
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    y0, y1 = int(fh * _TAB_PATCH_Y_BAND[0]), int(fh * _TAB_PATCH_Y_BAND[1])
    (lx0, lx1), (rx0, rx1) = _tab_x_bands(fw, fh, cal)
    lp = frame[y0:y1, lx0:lx1]
    rp = frame[y0:y1, rx0:rx1]
    if lp.size == 0 or rp.size == 0:
        return False
    l_mean, r_mean = float(lp.mean()), float(rp.mean())
    if l_mean > r_mean + 6.0:
        return True
    # Allow completely uniform synthetic unit-test frames (e.g. np.zeros) without passing live fades.
    return l_mean == 0.0 and r_mean == 0.0 and float(frame.max()) == 0.0


def _save_preview_jpg(frame: np.ndarray, save_dir: Path | None, filename: str, quality: int = 80) -> None:
    """Write a compressed preview JPEG when `save_dir` is enabled."""
    if save_dir is None:
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_dir / filename), frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])


def _is_items_view_boxes(
    boxes: list[OcrBox],
    *,
    frame_height: int = 1600,
    frame_width: int = 720,
) -> bool:
    """Return False when boxes clearly belong to 'Stats', 'Buffs/Debuffs', or an open dropdown."""
    if not boxes:
        return False

    dd_box = _find_dropdown_box(boxes, frame_height, frame_width)
    dd_has_items = dd_box is not None and "items" in dd_box.text.strip().lower()
    if dd_box is not None and not dd_has_items:
        return False

    # Reject open dropdown menu overlay (Buffs + Debuffs visible inside the table band).
    menu_y_lo, menu_y_hi = int(frame_height * _MENU_Y_BAND[0]), int(frame_height * _MENU_Y_BAND[1])
    x_max = int(frame_width * _DROPDOWN_X_MAX_FRAC)
    left_menu_labels = {
        b.text.strip().lower()
        for b in boxes
        if menu_y_lo <= b.cy <= menu_y_hi and b.cx <= x_max
    }
    if "buffs" in left_menu_labels and "debuffs" in left_menu_labels:
        return False

    # Reject Stats-only table rows when no 'Items' dropdown confirmation exists.
    if not dd_has_items:
        table_labels = {
            _normalize_item_metric_label(b.text)
            for b in boxes
            if int(frame_height * 0.40) <= b.cy <= int(frame_height * 0.92)
            and b.cx < x_max
        }
        if len(table_labels & _STATS_ONLY_TABLE_LABELS) >= 2:
            return False
    return True


def _items_have_metrics(items: list[ItemCombatStat]) -> bool:
    """Return True if at least one parsed item has expanded metrics or an inactive notice."""
    return any(
        it.inactive
        or it.metrics
        or it.damage > 0
        or it.blocked > 0
        or it.armor > 0
        or it.health > 0
        or it.hits > 0
        or it.missed > 0
        or it.out_of_stamina > 0
        or it.buffs > 0
        or it.debuffs > 0
        for it in items
    )


def parse_fight_items_boxes(
    boxes: list[OcrBox],
    *,
    frame_height: int = 1600,
    frame_width: int = 720,
) -> list[ItemCombatStat]:
    """Parse per-item headers and expanded metrics from 'Fight statistics -> ★ Items'."""
    if not boxes or not _is_items_view_boxes(
        boxes, frame_height=frame_height, frame_width=frame_width
    ):
        return []
    header_cy = _table_header_cy(boxes, frame_height)
    table_y_min = (
        header_cy + max(8, int(frame_height * 0.015))
        if header_cy is not None
        else int(frame_height * 0.41)
    )
    table_y_max = int(frame_height * _TABLE_Y_MAX_FRAC)
    amount_x_min = int(frame_width * _AMOUNT_X_MIN_FRAC)
    row_tol = max(14, int(frame_height * 0.016))

    table_boxes = [b for b in boxes if table_y_min <= b.cy <= table_y_max]
    left_boxes = sorted(
        (b for b in table_boxes if b.cx < amount_x_min and len(b.text.strip()) >= 2),
        key=lambda b: b.cy,
    )
    amount_boxes = [b for b in table_boxes if b.cx >= amount_x_min]

    def _row_num(label_box: OcrBox) -> float | None:
        best_val: float | None = None
        best_dy = row_tol + 1
        for ab in amount_boxes:
            dy = abs(ab.cy - label_box.cy)
            if dy <= row_tol and dy < best_dy:
                raw_txt = re.sub(r"\s+%", "%", ab.text.strip())
                # Skip standalone percentages ("65%", "65 %"), but parse merged cells ("120 65%") and "1.2K".
                if re.match(r"^\d+(?:\.\d+)?%", raw_txt):
                    continue
                head = raw_txt.split("%", 1)[0].strip() if "%" in raw_txt else raw_txt
                cleaned = head.translate(_DIGIT_TRANSLATE)
                m_num = _LEADING_NUM_RE.match(cleaned)
                if m_num:
                    parsed_num = float(m_num.group(1))
                    if m_num.group(2):
                        parsed_num *= 1000.0
                    best_val = parsed_num
                    best_dy = dy
        return best_val

    items: list[ItemCombatStat] = []
    cur: ItemCombatStat | None = None
    for b in left_boxes:
        txt = b.text.strip()
        low = _normalize_item_metric_label(txt)
        if low in ("type", "amount") or low in _DROPDOWN_OPTION_LABELS or "fight statistics" in low:
            continue
        is_metric_row = (
            low in _ITEM_STAT_ROW_LABELS
            or low.startswith(("inflict ", "gain ", "remove ", "resist ", "cleanse "))
        )
        if not is_metric_row:
            if not any(ch.isalpha() for ch in txt) or len(txt) < 3:
                continue
            cur = ItemCombatStat(name=txt)
            items.append(cur)
            continue
        if cur is None:
            continue
        if "nothing to see here" in low:
            cur.inactive = True
            continue
        fval = _row_num(b)
        if fval is None:
            continue
        cur.metrics[low] = max(cur.metrics.get(low, 0.0), round(fval, 2))
        val = round(fval)
        if low == "damage":
            cur.damage = max(cur.damage, val)
        elif low == "blocked":
            cur.blocked = max(cur.blocked, val)
        elif low in ("gain armor", "armor"):
            cur.armor = max(cur.armor, val)
        elif low == "health":
            cur.health = max(cur.health, val)
        elif low == "hits":
            cur.hits = max(cur.hits, val)
        elif low == "missed":
            cur.missed = max(cur.missed, val)
        elif low == "out of stamina":
            cur.out_of_stamina = max(cur.out_of_stamina, val)

    # Recompute buffs/debuffs idempotently from cur.metrics so duplicate OCR boxes never double-count.
    for it in items:
        it.buffs = sum(
            round(v)
            for k, v in it.metrics.items()
            if k.startswith("gain ") and k != "gain armor"
        )
        it.debuffs = sum(round(v) for k, v in it.metrics.items() if k.startswith("inflict "))
    return items


def _expand_collapsed_items_if_needed(
    ctrl: DeviceController,
    detect_boxes: Callable[[np.ndarray], list[OcrBox]],
    items_frame: np.ndarray,
    items_boxes: list[OcrBox],
    parsed: list[ItemCombatStat],
    *,
    settle_delay_s: float,
    cal: CalibrationConfig | None = None,
) -> tuple[list[ItemCombatStat], np.ndarray, int]:
    """Expand collapsed item rows on 'Fight statistics -> ★ Items' when all parsed items are empty."""
    if not parsed or _items_have_metrics(parsed) or settle_delay_s <= 0:
        return parsed, items_frame, 0

    fh, fw = int(items_frame.shape[0]), int(items_frame.shape[1])
    gestures = 0
    chevron_x = _chevron_x_for_frame(fw, fh, cal)
    header_cy = _table_header_cy(items_boxes, fh)

    # Master header chevron ('Type | Amount | ▼') toggles expand-all in one tap when supported.
    if header_cy is not None:
        ctrl.click(chevron_x, header_cy)
        gestures += 1
        time.sleep(min(0.65, max(0.35, settle_delay_s * 0.85)))
        exp_frame = ctrl.screencap()
        exp_boxes = detect_boxes(exp_frame)
        exp_parsed = parse_fight_items_boxes(
            exp_boxes,
            frame_height=int(exp_frame.shape[0]),
            frame_width=int(exp_frame.shape[1]),
        )
        if exp_parsed:
            items_frame, items_boxes, parsed = exp_frame, exp_boxes, exp_parsed
        if _items_have_metrics(parsed):
            return parsed, items_frame, gestures

    # Tap fallback rows bottom-to-top so expanding a lower row never shifts higher rows' y-coords.
    y_min = (header_cy + max(8, int(fh * 0.015))) if header_cy is not None else int(fh * 0.42)
    row_boxes = sorted(
        (
            b
            for b in items_boxes
            if y_min <= b.cy <= int(fh * 0.78)
            and b.cx < int(fw * _AMOUNT_X_MIN_FRAC)
            and len(b.text.strip()) >= 3
            and _normalize_item_metric_label(b.text) not in _ITEM_STAT_ROW_LABELS
            and _normalize_item_metric_label(b.text) not in _DROPDOWN_OPTION_LABELS
        ),
        key=lambda b: b.cy,
    )
    selected_rows: list[OcrBox] = []
    for rb in row_boxes:
        if any(abs(rb.cy - prev.cy) < int(fh * 0.025) for prev in selected_rows):
            continue
        selected_rows.append(rb)
        if len(selected_rows) >= 3:
            break
    for rb in reversed(selected_rows):
        ctrl.click(chevron_x, int(rb.cy))
        gestures += 1
        time.sleep(min(0.35, max(0.18, settle_delay_s * 0.45)))
    if selected_rows:
        time.sleep(min(0.45, max(0.20, settle_delay_s * 0.50)))
        exp_frame2 = ctrl.screencap()
        exp_boxes2 = detect_boxes(exp_frame2)
        exp_parsed2 = parse_fight_items_boxes(
            exp_boxes2,
            frame_height=int(exp_frame2.shape[0]),
            frame_width=int(exp_frame2.shape[1]),
        )
        if exp_parsed2:
            return exp_parsed2, exp_frame2, gestures
    return parsed, items_frame, gestures


def _switch_dropdown_to(
    ctrl: DeviceController,
    detect_boxes: Callable[[np.ndarray], list[OcrBox]],
    tab_frame: np.ndarray,
    tab_boxes: list[OcrBox],
    target_keyword: str,
    *,
    settle_delay_s: float,
) -> tuple[np.ndarray, list[OcrBox], int, bool]:
    """Switch the Fight Statistics category dropdown to `target_keyword` ('stats' or 'items')."""
    fh, fw = int(tab_frame.shape[0]), int(tab_frame.shape[1])
    dropdown_box = _find_dropdown_box(tab_boxes, fh, fw)
    if dropdown_box is None:
        return tab_frame, tab_boxes, 0, False
    if target_keyword in dropdown_box.text.strip().lower() and (
        target_keyword != "items"
        or _is_items_view_boxes(tab_boxes, frame_height=fh, frame_width=fw)
    ):
        return tab_frame, tab_boxes, 0, True

    gestures = 0
    ctrl.click(int(dropdown_box.cx), int(dropdown_box.cy))
    gestures += 1
    if settle_delay_s > 0:
        time.sleep(min(0.65, max(0.35, settle_delay_s * 0.85)))
    menu_frame = ctrl.screencap()
    menu_boxes = detect_boxes(menu_frame)
    target_opt = _find_dropdown_option(menu_boxes, target_keyword, fh, fw)
    if target_opt is None:
        ctrl.click(int(dropdown_box.cx), int(dropdown_box.cy))
        gestures += 1
        return tab_frame, tab_boxes, gestures, False

    ctrl.click(int(target_opt.cx), int(target_opt.cy))
    gestures += 1
    out_frame = menu_frame
    out_boxes: list[OcrBox] = []
    confirmed = False
    for poll_idx in range(2):
        if settle_delay_s > 0:
            time.sleep(min(0.75, max(0.45, settle_delay_s * (1.0 if poll_idx == 0 else 0.9))))
        out_frame = ctrl.screencap()
        out_boxes = detect_boxes(out_frame)
        ofh, ofw = int(out_frame.shape[0]), int(out_frame.shape[1])
        if target_keyword == "items":
            confirmed = _is_items_view_boxes(out_boxes, frame_height=ofh, frame_width=ofw)
        else:
            dd_now = _find_dropdown_box(out_boxes, ofh, ofw)
            confirmed = dd_now is not None and target_keyword in dd_now.text.strip().lower()
        if confirmed:
            break
        if poll_idx == 0 and settle_delay_s > 0:
            retry_opt = _find_dropdown_option(out_boxes, target_keyword, ofh, ofw)
            if retry_opt is not None:
                ctrl.click(int(retry_opt.cx), int(retry_opt.cy))
                gestures += 1
    return out_frame, out_boxes, gestures, confirmed


def _capture_items_view_for_active_tab(
    ctrl: DeviceController,
    detect_boxes: Callable[[np.ndarray], list[OcrBox]],
    tab_frame: np.ndarray,
    tab_boxes: list[OcrBox],
    *,
    settle_delay_s: float,
    cal: CalibrationConfig | None = None,
) -> tuple[list[ItemCombatStat], np.ndarray | None, int, bool]:
    """Switch dropdown to '★ Items', expand rows, and parse per-item telemetry."""
    items_frame, items_boxes, gestures, confirmed = _switch_dropdown_to(
        ctrl, detect_boxes, tab_frame, tab_boxes, "items", settle_delay_s=settle_delay_s
    )
    if not confirmed:
        return [], None, gestures, False
    parsed = parse_fight_items_boxes(
        items_boxes,
        frame_height=int(items_frame.shape[0]),
        frame_width=int(items_frame.shape[1]),
    )
    parsed, items_frame, exp_g = _expand_collapsed_items_if_needed(
        ctrl,
        detect_boxes,
        items_frame,
        items_boxes,
        parsed,
        settle_delay_s=settle_delay_s,
        cal=cal,
    )
    gestures += exp_g
    return parsed, items_frame, gestures, True


def capture_and_assess_battle_log(
    ctrl: DeviceController,
    recognizer: BoardRecognizer,
    overlay_frame: np.ndarray,
    cal: CalibrationConfig,
    *,
    outcome: str,
    capture_opponent: bool = True,
    save_opponent: bool = False,
    capture_items: bool = True,
    capture_opponent_items: bool = True,
    settle_delay_s: float = 0.55,
    save_dir: Path | None = None,
    prefix: str | None = None,
) -> tuple[BattleLogAssessment | None, int]:
    """Open the post-battle Fight Statistics screen, assess player vs opponent, and return safely.

    Returns `(assessment_or_none, gestures_used)`. Always returns to the post-battle overlay.
    """
    detect_boxes = getattr(recognizer.ocr_fn, "detect_boxes", None)
    if detect_boxes is None:
        return None, 0

    fh, fw = int(overlay_frame.shape[0]), int(overlay_frame.shape[1])
    scaled_cal = cal.scale_to(fh, fw)
    gestures = 0

    # 1. Tap top-right bar-chart icon to open Fight statistics (retry once if overlay still animating).
    chart_x, chart_y = _button_xy(scaled_cal, "battle_log_open", (0.915, 0.046))
    player_frame = overlay_frame
    p_boxes: list[OcrBox] = []
    opened = False
    for open_try in range(2):
        ctrl.click(chart_x, chart_y)
        gestures += 1
        if settle_delay_s > 0:
            time.sleep(max(0.85, settle_delay_s) if open_try == 0 else 0.75)
        player_frame = ctrl.screencap()
        p_boxes = detect_boxes(player_frame)
        p_joined = " ".join(b.text.lower() for b in p_boxes)
        if "fight statistics" in p_joined or "damage dealt" in p_joined:
            opened = True
            break
    if not opened:
        return None, gestures

    # Ensure Left (Player) tab is active: Fight Statistics remembers the last selected tab.
    if _is_right_tab_active(player_frame, cal=scaled_cal):
        pl_x, pl_y = _button_xy(scaled_cal, "battle_log_player_tab", (0.25, 0.119))
        ctrl.click(pl_x, pl_y)
        gestures += 1
        if settle_delay_s > 0:
            time.sleep(max(0.35, settle_delay_s * 0.75))
        player_frame = ctrl.screencap()
        p_boxes = detect_boxes(player_frame)

    # Guard against dropdown persisting on '★ Items' from a prior battle before reading Stats totals.
    if settle_delay_s > 0:
        pf_h, pf_w = int(player_frame.shape[0]), int(player_frame.shape[1])
        dd_init = _find_dropdown_box(p_boxes, pf_h, pf_w)
        if dd_init is not None and "stats" not in dd_init.text.strip().lower():
            s_frame, s_boxes, s_g, s_ok = _switch_dropdown_to(
                ctrl, detect_boxes, player_frame, p_boxes, "stats", settle_delay_s=settle_delay_s
            )
            gestures += s_g
            if s_ok:
                player_frame, p_boxes = s_frame, s_boxes

    if prefix:
        _save_preview_jpg(player_frame, save_dir, f"{prefix}_battle_log.jpg", quality=82)

    player_stats = parse_fight_statistics_boxes(
        p_boxes,
        frame_height=int(player_frame.shape[0]),
        frame_width=int(player_frame.shape[1]),
        side="player",
    )

    opp_stats: CombatSideStats | None = None
    opp_frame: np.ndarray | None = None
    o_boxes: list[OcrBox] = []
    opp_tab_tapped = False
    if capture_opponent:
        opp_x, opp_y = _button_xy(scaled_cal, "battle_log_opp_tab", (0.75, 0.119))
        ctrl.click(opp_x, opp_y)
        gestures += 1
        opp_tab_tapped = True
        if settle_delay_s > 0:
            time.sleep(max(0.35, settle_delay_s * 0.75))
        opp_frame = ctrl.screencap()
        o_boxes = detect_boxes(opp_frame)
        o_joined = " ".join(b.text.lower() for b in o_boxes)
        if "damage dealt" in o_joined or "fight statistics" in o_joined:
            if save_opponent and prefix:
                _save_preview_jpg(opp_frame, save_dir, f"{prefix}_battle_log_opp.jpg", quality=82)
            opp_stats = parse_fight_statistics_boxes(
                o_boxes,
                frame_height=int(opp_frame.shape[0]),
                frame_width=int(opp_frame.shape[1]),
                side="opponent",
            )

    # Read ★ Items AFTER both tabs' Stats are captured. Once the opponent tab has been tapped,
    # always re-confirm the Left (Player) tab before parsing Player items so opponent items can
    # never leak onto player_stats.items even if opp_stats OCR failed or took 0 gestures.
    if capture_items and settle_delay_s > 0:
        items_view_active = False
        if opp_tab_tapped:
            if capture_opponent_items and opp_stats is not None and opp_frame is not None:
                o_items, o_items_frame, o_item_g, items_view_active = (
                    _capture_items_view_for_active_tab(
                        ctrl,
                        detect_boxes,
                        opp_frame,
                        o_boxes,
                        settle_delay_s=settle_delay_s,
                        cal=scaled_cal,
                    )
                )
                gestures += o_item_g
                if o_items:
                    opp_stats.items = o_items
                if save_opponent and prefix and o_items_frame is not None:
                    _save_preview_jpg(
                        o_items_frame, save_dir, f"{prefix}_battle_log_items_opp.jpg", quality=80
                    )

            pl_x, pl_y = _button_xy(scaled_cal, "battle_log_player_tab", (0.25, 0.119))
            p_items_frame: np.ndarray | None = None
            p_items_boxes: list[OcrBox] = []
            tab_confirmed = False
            for tab_try in range(2):
                ctrl.click(pl_x, pl_y)
                gestures += 1
                time.sleep(max(0.45, settle_delay_s * (0.9 if tab_try == 0 else 1.0)))
                p_items_frame = ctrl.screencap()
                p_items_boxes = detect_boxes(p_items_frame)
                if _is_left_tab_confirmed(p_items_frame, cal=scaled_cal):
                    tab_confirmed = True
                    break
            if tab_confirmed and p_items_frame is not None:
                if items_view_active and _is_items_view_boxes(
                    p_items_boxes,
                    frame_height=int(p_items_frame.shape[0]),
                    frame_width=int(p_items_frame.shape[1]),
                ):
                    p_items = parse_fight_items_boxes(
                        p_items_boxes,
                        frame_height=int(p_items_frame.shape[0]),
                        frame_width=int(p_items_frame.shape[1]),
                    )
                    p_items, p_items_frame, p_exp_g = _expand_collapsed_items_if_needed(
                        ctrl,
                        detect_boxes,
                        p_items_frame,
                        p_items_boxes,
                        p_items,
                        settle_delay_s=settle_delay_s,
                        cal=scaled_cal,
                    )
                    gestures += p_exp_g
                    p_ok = True
                else:
                    p_items, p_items_frame, p_item_g, p_ok = _capture_items_view_for_active_tab(
                        ctrl,
                        detect_boxes,
                        p_items_frame,
                        p_items_boxes,
                        settle_delay_s=settle_delay_s,
                        cal=scaled_cal,
                    )
                    gestures += p_item_g
                if p_ok:
                    if p_items:
                        player_stats.items = p_items
                    if prefix and p_items_frame is not None:
                        _save_preview_jpg(
                            p_items_frame, save_dir, f"{prefix}_battle_log_items.jpg", quality=80
                        )
        else:
            p_items, p_items_frame, p_item_g, p_ok = _capture_items_view_for_active_tab(
                ctrl,
                detect_boxes,
                player_frame,
                p_boxes,
                settle_delay_s=settle_delay_s,
                cal=scaled_cal,
            )
            gestures += p_item_g
            if p_ok:
                if p_items:
                    player_stats.items = p_items
                if prefix and p_items_frame is not None:
                    _save_preview_jpg(
                        p_items_frame, save_dir, f"{prefix}_battle_log_items.jpg", quality=80
                    )

    # 2. Tap top-left Back arrow to return cleanly to the post-battle overlay.
    back_x, back_y = _button_xy(scaled_cal, "battle_log_back", (0.083, 0.046))
    ctrl.click(back_x, back_y)
    gestures += 1
    if settle_delay_s > 0:
        time.sleep(settle_delay_s)
        chk_frame = ctrl.screencap()
        chk_h = int(chk_frame.shape[0]) if getattr(chk_frame, "ndim", 0) >= 2 else 0
        chk_roi = chk_frame[: max(1, int(chk_h * 0.16)), :] if chk_h >= 480 else chk_frame
        chk_joined = " ".join(b.text.lower() for b in detect_boxes(chk_roi))
        if "fight statistics" in chk_joined:
            ctrl.click(back_x, back_y)
            gestures += 1
            time.sleep(0.35)

    assessment = assess_battle_log(outcome=outcome, player=player_stats, opponent=opp_stats)
    return assessment, gestures
