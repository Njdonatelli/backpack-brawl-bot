"""Persistent daily revenue ledger, HUD currency parser, cooldown parser, and quest reader."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backpack_brawl_bot.vision.ocr import OcrBox

_COOLDOWN_PART_RE = re.compile(r"(\d+)\s*([dhms])", re.IGNORECASE)
_INT_TOKEN_RE = re.compile(r"^\d[\d,]*$")
_PROGRESS_RE = re.compile(r"(\d+)\s*/\s*(\d+)")


@dataclass(frozen=True)
class HudCurrencies:
    """Currencies parsed from the top HUD bar (`y <= 0.095`)."""

    account_level: int | None = None
    secondary_qty: int | None = None  # Pickaxes (Relics), Tickets (Events), Wildflowers (Garden), Cookies (Yule)
    gems: int | None = None
    coins: int | None = None


@dataclass
class ActiveQuest:
    """Single active Quest parsed from the Quests modal."""

    title: str
    objective: str
    progress: int = 0
    target: int = 0
    xp_reward: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.target - self.progress)

    @property
    def is_complete(self) -> bool:
        return self.target > 0 and self.progress >= self.target


@dataclass
class SurfaceSchedule:
    """Per-surface last run timestamp, parsed cooldown, and total claims."""

    last_run_ts: float = 0.0
    next_due_ts: float = 0.0
    claims_today: int = 0
    coins_earned_today: int = 0
    gems_earned_today: int = 0
    last_status: str = ""


@dataclass
class DailyRevenueState:
    """Persistent daily revenue ledger across Home sweeps and ranked matches."""

    day_key: str = field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d"))
    coins_earned_today: int = 0
    gems_earned_today: int = 0
    pickaxes_spent_today: int = 0
    chests_opened_today: int = 0
    garden_harvests_today: int = 0
    daily_deals_bought_today: int = 0
    event_runs_today: int = 0
    last_hud: dict[str, int | None] = field(default_factory=dict)
    surfaces: dict[str, SurfaceSchedule] = field(default_factory=dict)
    active_quests: list[ActiveQuest] = field(default_factory=list)

    def roll_day_if_needed(self, now_ts: float | None = None) -> bool:
        """Reset daily counters when UTC date rolls over."""
        now_dt = datetime.fromtimestamp(now_ts or time.time(), tz=UTC)
        today = now_dt.strftime("%Y-%m-%d")
        if self.day_key == today:
            return False
        self.day_key = today
        self.coins_earned_today = 0
        self.gems_earned_today = 0
        self.pickaxes_spent_today = 0
        self.chests_opened_today = 0
        self.garden_harvests_today = 0
        self.daily_deals_bought_today = 0
        self.event_runs_today = 0
        for sched in self.surfaces.values():
            sched.claims_today = 0
            sched.coins_earned_today = 0
            sched.gems_earned_today = 0
        return True

    def is_surface_due(
        self,
        surface: str,
        *,
        default_cooldown_s: float,
        has_red_badge: bool = False,
        now_ts: float | None = None,
    ) -> bool:
        """Return True if a revenue surface should be swept now."""
        now = now_ts if now_ts is not None else time.time()
        sched = self.surfaces.get(surface)
        if sched is None:
            return True
        if has_red_badge and (now - sched.last_run_ts) >= 90.0:
            return True
        if sched.next_due_ts > 0.0:
            return now >= sched.next_due_ts
        return (now - sched.last_run_ts) >= default_cooldown_s

    def record_surface_run(
        self,
        surface: str,
        *,
        claims: int = 0,
        coins_delta: int = 0,
        gems_delta: int = 0,
        cooldown_s: float | None = None,
        default_cooldown_s: float = 1800.0,
        status: str = "ok",
        now_ts: float | None = None,
    ) -> None:
        """Record completion and next due timestamp for `surface`."""
        now = now_ts if now_ts is not None else time.time()
        self.roll_day_if_needed(now)
        sched = self.surfaces.setdefault(surface, SurfaceSchedule())
        sched.last_run_ts = now
        eff_cd = cooldown_s if (cooldown_s is not None and cooldown_s > 0) else default_cooldown_s
        sched.next_due_ts = now + eff_cd
        sched.claims_today += max(0, claims)
        if coins_delta > 0:
            sched.coins_earned_today += coins_delta
            self.coins_earned_today += coins_delta
        if gems_delta > 0:
            sched.gems_earned_today += gems_delta
            self.gems_earned_today += gems_delta
        sched.last_status = status

    def save(self, path: Path) -> None:
        """Persist ledger as formatted JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "day_key": self.day_key,
            "coins_earned_today": self.coins_earned_today,
            "gems_earned_today": self.gems_earned_today,
            "pickaxes_spent_today": self.pickaxes_spent_today,
            "chests_opened_today": self.chests_opened_today,
            "garden_harvests_today": self.garden_harvests_today,
            "daily_deals_bought_today": self.daily_deals_bought_today,
            "event_runs_today": self.event_runs_today,
            "last_hud": dict(self.last_hud),
            "surfaces": {k: asdict(v) for k, v in self.surfaces.items()},
            "active_quests": [asdict(q) for q in self.active_quests],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> DailyRevenueState:
        """Load persisted ledger if present, else return a fresh state."""
        if not path.exists():
            return cls()
        try:
            raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        surfaces = {
            k: SurfaceSchedule(**v)
            for k, v in (raw.get("surfaces") or {}).items()
            if isinstance(v, dict)
        }
        quests = [
            ActiveQuest(**q)
            for q in (raw.get("active_quests") or [])
            if isinstance(q, dict) and "objective" in q
        ]
        state = cls(
            day_key=str(raw.get("day_key") or datetime.now(UTC).strftime("%Y-%m-%d")),
            coins_earned_today=int(raw.get("coins_earned_today", 0)),
            gems_earned_today=int(raw.get("gems_earned_today", 0)),
            pickaxes_spent_today=int(raw.get("pickaxes_spent_today", 0)),
            chests_opened_today=int(raw.get("chests_opened_today", 0)),
            garden_harvests_today=int(raw.get("garden_harvests_today", 0)),
            daily_deals_bought_today=int(raw.get("daily_deals_bought_today", 0)),
            event_runs_today=int(raw.get("event_runs_today", 0)),
            last_hud=dict(raw.get("last_hud") or {}),
            surfaces=surfaces,
            active_quests=quests,
        )
        state.roll_day_if_needed()
        return state


def parse_cooldown_seconds(text: str) -> float | None:
    """Parse Backpack Brawl timer strings like '2h 59m', '4d 4h', '53m 24s', '0s' into seconds."""
    if not text:
        return None
    matches = _COOLDOWN_PART_RE.findall(text)
    if not matches:
        return None
    unit_mult = {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0}
    total = 0.0
    for num_s, unit in matches:
        total += float(int(num_s)) * unit_mult[unit.lower()]
    return total


def parse_hud_currencies(boxes: list[OcrBox], frame_h: int, frame_w: int) -> HudCurrencies:
    """Parse top-bar account level, secondary resource (pickaxes/tickets/wildflowers/cookies), gems, and coins.

    Verified across both emulator (1080x2400, HUD y~0.029) and phone (1440x3120, HUD y~0.068).
    """
    if not boxes or frame_h <= 0 or frame_w <= 0:
        return HudCurrencies()
    level: int | None = None
    secondary: int | None = None
    gems: int | None = None
    coins: int | None = None

    for b in boxes:
        yf = b.cy / frame_h
        xf = b.cx / frame_w
        if yf > 0.095 or yf < 0.012:
            continue
        tok = b.text.strip().replace(" ", "")
        if not _INT_TOKEN_RE.match(tok):
            continue
        val = int(tok.replace(",", ""))
        if xf <= 0.12:
            level = val
        elif 0.36 <= xf <= 0.52:
            secondary = val
        elif 0.54 <= xf <= 0.72:
            gems = val
        elif xf >= 0.74:
            coins = val

    return HudCurrencies(
        account_level=level,
        secondary_qty=secondary,
        gems=gems,
        coins=coins,
    )


def parse_active_quests(boxes: list[OcrBox], frame_h: int, frame_w: int) -> list[ActiveQuest]:
    """Extract active quest rows (objective text + progress/target + XP) from the Quests modal."""
    if not boxes or frame_h <= 0 or frame_w <= 0:
        return []
    screen_low = " ".join(b.text.lower() for b in boxes)
    if "battle" in screen_low and "daily boost" in screen_low:
        return []
    # Active quest cards sit in the lower half of the Quests modal (y in [0.55, 0.90]).
    quest_boxes = sorted(
        (b for b in boxes if 0.55 <= (b.cy / frame_h) <= 0.90),
        key=lambda b: (b.cy, b.cx),
    )
    if not quest_boxes:
        return []

    # Group OCR boxes into horizontal bands (~0.14*H per quest card).
    cards: list[list[OcrBox]] = []
    for b in quest_boxes:
        if not cards or abs(b.cy - cards[-1][0].cy) > frame_h * 0.11:
            cards.append([b])
        else:
            cards[-1].append(b)

    quests: list[ActiveQuest] = []
    for card in cards:
        joined = " ".join(b.text.strip() for b in sorted(card, key=lambda x: (x.cy, x.cx)))
        low = joined.lower()
        if "quest completed" in low or "new quest in" in low or "refill quests" in low:
            continue
        prog_m = _PROGRESS_RE.search(joined)
        if prog_m is None:
            continue
        prog = int(prog_m.group(1))
        tgt = int(prog_m.group(2))
        if tgt <= 1:
            continue
        # Look for XP badge on the left edge (x < 0.18).
        xp = 0
        for b in card:
            if (b.cx / frame_w) < 0.18 and b.text.strip().isdigit():
                xp = int(b.text.strip())
                break
        # Objective words usually contain an action verb (deal, cleanse, inflict, win, gain, buy, spend, play, block, heal).
        quests.append(
            ActiveQuest(
                title=card[0].text.strip(),
                objective=joined,
                progress=prog,
                target=tgt,
                xp_reward=xp,
            )
        )
    return quests
