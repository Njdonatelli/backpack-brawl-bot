"""Post-battle Fight Statistics OCR parser, diagnostic assessor, and capture helper."""

from __future__ import annotations

import re
import time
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
    inactive: bool = False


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
    uses_remaining = 0
    for box in boxes:
        txt = box.text.strip()
        if btn_box is None and _GET_HEART_RE.search(txt):
            btn_box = box
        m_uses = _USES_RE.search(txt)
        if m_uses:
            uses_remaining = max(uses_remaining, int(m_uses.group(1)))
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
    """Return calibrated button center or proportional fallback."""
    roi = cal.buttons.get(name)
    if roi is not None:
        return roi.x + roi.width // 2, roi.y + roi.height // 2
    return (
        int(cal.resolution.width * fallback_frac[0]),
        int(cal.resolution.height * fallback_frac[1]),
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
        "remove armor",
        "remove stamina",
        "remove luck",
        "remove thorns",
        "remove haste",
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


def parse_fight_items_boxes(
    boxes: list[OcrBox],
    *,
    frame_height: int = 1600,
    frame_width: int = 720,
) -> list[ItemCombatStat]:
    """Parse per-item headers and expanded metrics from 'Fight statistics -> ★ Items'."""
    if not boxes:
        return []
    table_y_min = int(frame_height * 0.41)
    table_y_max = int(frame_height * 0.90)
    amount_x_min = int(frame_width * 0.50)
    row_tol = max(14, int(frame_height * 0.016))

    table_boxes = [b for b in boxes if table_y_min <= b.cy <= table_y_max]
    left_boxes = sorted(
        (b for b in table_boxes if b.cx < amount_x_min and len(b.text.strip()) >= 2),
        key=lambda b: b.cy,
    )
    amount_boxes = [b for b in table_boxes if b.cx >= amount_x_min]

    def _row_num(label_box: OcrBox) -> int | None:
        best_val: int | None = None
        best_dy = row_tol + 1
        for ab in amount_boxes:
            dy = abs(ab.cy - label_box.cy)
            if dy <= row_tol and dy < best_dy:
                # Ignore percentage column ("65%"); prefer the integer/float metric bar value.
                raw_txt = ab.text.strip()
                if "%" in raw_txt:
                    continue
                cleaned = raw_txt.translate(_DIGIT_TRANSLATE)
                m_num = re.fullmatch(r"\d+(?:\.\d+)?", cleaned)
                if m_num:
                    best_val = round(float(m_num.group(0)))
                    best_dy = dy
        return best_val

    items: list[ItemCombatStat] = []
    cur: ItemCombatStat | None = None
    for b in left_boxes:
        txt = b.text.strip()
        low = txt.lower()
        if low in ("type", "amount"):
            continue
        is_metric_row = (
            low in _ITEM_STAT_ROW_LABELS
            or low.startswith(("inflict ", "gain ", "remove ", "resist ", "cleanse "))
        )
        if not is_metric_row:
            # Filter out stray pure numbers or punctuation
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
        val = _row_num(b)
        if val is None:
            continue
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
    return items


def _capture_items_view_for_active_tab(
    ctrl: DeviceController,
    detect_boxes: Any,
    tab_frame: np.ndarray,
    tab_boxes: list[OcrBox],
    *,
    settle_delay_s: float,
) -> tuple[list[ItemCombatStat], int]:
    """Switch the 'Fight statistics' category dropdown from 'Stats' to '★ Items' and parse items."""
    fh, fw = int(tab_frame.shape[0]), int(tab_frame.shape[1])
    dropdown_box = next(
        (
            b
            for b in tab_boxes
            if int(fh * 0.33) <= b.cy <= int(fh * 0.42)
            and b.cx <= int(fw * 0.55)
            and any(k in b.text.strip().lower() for k in ("stats", "items", "buffs", "debuffs"))
        ),
        None,
    )
    if dropdown_box is None:
        return [], 0
    if "items" in dropdown_box.text.strip().lower():
        return parse_fight_items_boxes(tab_boxes, frame_height=fh, frame_width=fw), 0

    gestures = 0
    ctrl.click(int(dropdown_box.cx), int(dropdown_box.cy))
    gestures += 1
    if settle_delay_s > 0:
        time.sleep(min(0.45, max(0.25, settle_delay_s * 0.65)))
    menu_frame = ctrl.screencap()
    menu_boxes = detect_boxes(menu_frame)
    items_opt = next(
        (
            b
            for b in menu_boxes
            if int(fh * 0.40) <= b.cy <= int(fh * 0.65)
            and b.cx <= int(fw * 0.55)
            and "items" in b.text.strip().lower()
        ),
        None,
    )
    if items_opt is None:
        # Dismiss open dropdown safely by tapping the dropdown header again.
        ctrl.click(int(dropdown_box.cx), int(dropdown_box.cy))
        gestures += 1
        return [], gestures

    ctrl.click(int(items_opt.cx), int(items_opt.cy))
    gestures += 1
    if settle_delay_s > 0:
        time.sleep(min(0.45, max(0.25, settle_delay_s * 0.65)))
    items_frame = ctrl.screencap()
    items_boxes = detect_boxes(items_frame)
    parsed = parse_fight_items_boxes(
        items_boxes,
        frame_height=int(items_frame.shape[0]),
        frame_width=int(items_frame.shape[1]),
    )
    return parsed, gestures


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

    # Ensure Left (Player) tab is active: Fight Statistics remembers the last selected tab,
    # and the active tab header has noticeably higher brightness than the inactive tab.
    pf_h, pf_w = int(player_frame.shape[0]), int(player_frame.shape[1])
    tab_y0, tab_y1 = int(pf_h * 0.092), int(pf_h * 0.112)
    left_patch = player_frame[tab_y0:tab_y1, int(pf_w * 0.05) : int(pf_w * 0.45)]
    right_patch = player_frame[tab_y0:tab_y1, int(pf_w * 0.55) : int(pf_w * 0.95)]
    if left_patch.size > 0 and right_patch.size > 0 and float(right_patch.mean()) > float(left_patch.mean()) + 6.0:
        pl_x, pl_y = _button_xy(scaled_cal, "battle_log_player_tab", (0.25, 0.119))
        ctrl.click(pl_x, pl_y)
        gestures += 1
        if settle_delay_s > 0:
            time.sleep(max(0.35, settle_delay_s * 0.75))
        player_frame = ctrl.screencap()
        p_boxes = detect_boxes(player_frame)

    if save_dir is not None and prefix:
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(save_dir / f"{prefix}_battle_log.jpg"),
            player_frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), 82],
        )

    player_stats = parse_fight_statistics_boxes(
        p_boxes, frame_height=int(player_frame.shape[0]), frame_width=int(player_frame.shape[1]), side="player"
    )

    opp_stats: CombatSideStats | None = None
    opp_frame: np.ndarray | None = None
    o_boxes: list[OcrBox] = []
    if capture_opponent:
        opp_x, opp_y = _button_xy(scaled_cal, "battle_log_opp_tab", (0.75, 0.119))
        ctrl.click(opp_x, opp_y)
        gestures += 1
        if settle_delay_s > 0:
            time.sleep(max(0.35, settle_delay_s * 0.75))
        opp_frame = ctrl.screencap()
        o_boxes = detect_boxes(opp_frame)
        o_joined = " ".join(b.text.lower() for b in o_boxes)
        if "damage dealt" in o_joined or "fight statistics" in o_joined:
            if save_opponent and save_dir is not None and prefix:
                save_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(
                    str(save_dir / f"{prefix}_battle_log_opp.jpg"),
                    opp_frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 82],
                )
            opp_stats = parse_fight_statistics_boxes(
                o_boxes,
                frame_height=int(opp_frame.shape[0]),
                frame_width=int(opp_frame.shape[1]),
                side="opponent",
            )

    # Read ★ Items view AFTER both tabs' Stats are captured (Fight Statistics remembers the
    # dropdown selection across tabs, so switching once captures both opponent and player items).
    if capture_items and settle_delay_s > 0:
        if opp_stats is not None and opp_frame is not None:
            o_items, o_item_g = _capture_items_view_for_active_tab(
                ctrl,
                detect_boxes,
                opp_frame,
                o_boxes,
                settle_delay_s=settle_delay_s,
            )
            gestures += o_item_g
            if o_items:
                opp_stats.items = o_items
            if o_item_g > 0:
                pl_x, pl_y = _button_xy(scaled_cal, "battle_log_player_tab", (0.25, 0.119))
                ctrl.click(pl_x, pl_y)
                gestures += 1
                time.sleep(max(0.30, settle_delay_s * 0.65))
                p_items_frame = ctrl.screencap()
                p_items_boxes = detect_boxes(p_items_frame)
                p_items = parse_fight_items_boxes(
                    p_items_boxes,
                    frame_height=int(p_items_frame.shape[0]),
                    frame_width=int(p_items_frame.shape[1]),
                )
                if p_items:
                    player_stats.items = p_items
        else:
            p_items, p_item_g = _capture_items_view_for_active_tab(
                ctrl,
                detect_boxes,
                player_frame,
                p_boxes,
                settle_delay_s=settle_delay_s,
            )
            gestures += p_item_g
            if p_items:
                player_stats.items = p_items

    # 2. Tap top-left Back arrow to return cleanly to the post-battle overlay.
    back_x, back_y = _button_xy(scaled_cal, "battle_log_back", (0.083, 0.046))
    ctrl.click(back_x, back_y)
    gestures += 1
    if settle_delay_s > 0:
        time.sleep(settle_delay_s)
        chk_frame = ctrl.screencap()
        chk_joined = " ".join(b.text.lower() for b in detect_boxes(chk_frame))
        if "fight statistics" in chk_joined:
            ctrl.click(back_x, back_y)
            gestures += 1
            time.sleep(0.35)

    assessment = assess_battle_log(outcome=outcome, player=player_stats, opponent=opp_stats)
    return assessment, gestures
