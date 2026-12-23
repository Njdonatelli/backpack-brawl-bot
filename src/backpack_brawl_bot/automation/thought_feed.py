"""Real-time structured thought-stream emitter, run-log adapter, and terminal formatter."""

from __future__ import annotations

import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_THOUGHTS_PATH = Path("runs/live_thoughts.jsonl")

# Valid short tags for live thought feed entries (uppercase in UI & terminal).
VALID_TAGS = frozenset(
    {
        "SESSION",
        "SCREEN",
        "THINK",
        "VISION",
        "INSPECT",
        "OFFER",
        "BUY",
        "SKIP",
        "PLACE",
        "BANISH",
        "LOCK",
        "SELL",
        "SWAP",
        "REROLL",
        "REPACK",
        "CPSAT",
        "CRAFT",
        "RESCUE",
        "ACTION",
        "BATTLE",
        "STATS",
        "REWARD",
        "REVENUE",
        "MINIGAME",
        "EVENT",
        "HEART",
        "ALERT",
        "WATCHDOG",
        "REASSESS",
    }
)

_ANSI_RESET = "\033[0m"
_ANSI_DIM = "\033[90m"
_ANSI_TAG_COLORS: dict[str, str] = {
    "SESSION": "\033[96m",
    "SCREEN": "\033[94m",
    "THINK": "\033[36m",
    "VISION": "\033[36m",
    "INSPECT": "\033[96m",
    "OFFER": "\033[37m",
    "BUY": "\033[92m",
    "SKIP": "\033[90m",
    "PLACE": "\033[92m",
    "BANISH": "\033[95m",
    "LOCK": "\033[94m",
    "SELL": "\033[93m",
    "SWAP": "\033[92m",
    "REROLL": "\033[33m",
    "REPACK": "\033[93m",
    "CPSAT": "\033[93m",
    "CRAFT": "\033[92m",
    "RESCUE": "\033[93m",
    "ACTION": "\033[37m",
    "BATTLE": "\033[96m",
    "STATS": "\033[92m",
    "REWARD": "\033[92m",
    "REVENUE": "\033[92m",
    "MINIGAME": "\033[95m",
    "EVENT": "\033[95m",
    "HEART": "\033[92m",
    "ALERT": "\033[91m",
    "WATCHDOG": "\033[91m",
    "REASSESS": "\033[95m",
}

_LEVEL_BY_TAG: dict[str, str] = {
    "BUY": "ok",
    "PLACE": "ok",
    "CRAFT": "ok",
    "STATS": "ok",
    "REWARD": "ok",
    "REVENUE": "ok",
    "HEART": "ok",
    "MINIGAME": "sig",
    "EVENT": "sig",
    "SESSION": "sig",
    "REASSESS": "sig",
    "WATCHDOG": "bad",
    "ALERT": "warn",
    "BANISH": "bad",
    "SELL": "warn",
    "SWAP": "ok",
    "REPACK": "warn",
    "CPSAT": "info",
    "RESCUE": "warn",
    "REROLL": "warn",
    "SKIP": "muted",
    "INSPECT": "info",
    "VISION": "info",
    "ACTION": "info",
    "OFFER": "info",
    "THINK": "info",
    "SCREEN": "info",
    "LOCK": "info",
    "BATTLE": "info",
}


class ThoughtFeed:
    """Thread-safe, append-only JSONL writer for sub-second bot decision telemetry."""

    def __init__(
        self,
        path: Path = DEFAULT_THOUGHTS_PATH,
        *,
        enabled: bool = True,
        hero: str = "ronan",
        bot_version: str = "",
        echo_stdout: bool = False,
        truncate_on_start: bool = False,
    ) -> None:
        self.path = path
        self.enabled = enabled
        self.hero = hero
        self.bot_version = bot_version
        self.echo_stdout = echo_stdout
        self._lock = threading.Lock()
        self._seq = 0
        self.match_idx = 1
        self.round_num = 0
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if truncate_on_start:
                self.path.write_text("", encoding="utf-8")

    def set_context(self, *, match_idx: int | None = None, round_num: int | None = None) -> None:
        """Update active match and round metadata attached to subsequent thoughts."""
        if match_idx is not None:
            self.match_idx = int(match_idx)
        if round_num is not None:
            self.round_num = int(round_num)

    def emit(
        self,
        tag: str,
        message: str,
        *,
        level: str | None = None,
        match_idx: int | None = None,
        round_num: int | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Append one structured thought event; never raises on I/O errors."""
        if not self.enabled:
            return None
        norm_tag = tag.strip().upper()
        if norm_tag not in VALID_TAGS:
            norm_tag = "THINK"
        now = time.time()
        ts_str = datetime.fromtimestamp(now).strftime("%H:%M:%S")
        with self._lock:
            self._seq += 1
            record: dict[str, Any] = {
                "seq": self._seq,
                "ts": round(now, 3),
                "time": ts_str,
                "tag": norm_tag,
                "level": level or _LEVEL_BY_TAG.get(norm_tag, "info"),
                "hero": self.hero,
                "version": self.bot_version,
                "match_idx": self.match_idx if match_idx is None else int(match_idx),
                "round_num": self.round_num if round_num is None else int(round_num),
                "msg": message,
            }
            if meta:
                record["meta"] = meta
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            except OSError:
                return None
            if self.echo_stdout:
                try:
                    print(format_thought_line(record, ansi=sys.stdout.isatty()), flush=True)
                except OSError:
                    pass
            return record


def resolve_live_feed_path(
    runs_dir: Path = Path("runs"),
    explicit_file: Path | None = None,
) -> Path | None:
    """Return the freshest live feed file: `live_thoughts.jsonl` or newest `run_*.jsonl`."""
    if explicit_file is not None:
        return explicit_file
    candidates: list[Path] = []
    thoughts = runs_dir / "live_thoughts.jsonl"
    if thoughts.exists() and thoughts.stat().st_size > 0:
        candidates.append(thoughts)
    if runs_dir.exists():
        run_logs = sorted(
            (p for p in runs_dir.glob("run_*.jsonl") if p.is_file() and p.stat().st_size > 0),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if run_logs:
            candidates.append(run_logs[0])
    if not candidates:
        return thoughts if thoughts.exists() else None
    # Prefer live_thoughts.jsonl whenever it was updated within 30s of the newest run log.
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    if (
        thoughts in candidates
        and candidates[0] != thoughts
        and abs(candidates[0].stat().st_mtime - thoughts.stat().st_mtime) <= 30.0
    ):
        return thoughts
    return candidates[0]


def parse_feed_line(raw_line: str) -> dict[str, Any] | None:
    """Parse either a native `ThoughtEvent` line or a `run_*.jsonl` record into normalized form."""
    line = raw_line.strip()
    if not line:
        return None
    try:
        rec = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(rec, dict):
        return None
    if "tag" in rec and "msg" in rec:
        return rec
    return run_record_to_thought(rec)


def run_record_to_thought(rec: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a legacy `runs/run_*.jsonl` record into a normalized thought event."""
    now = time.time()
    ts_str = datetime.fromtimestamp(now).strftime("%H:%M:%S")
    ev = rec.get("event")
    screen = rec.get("screen")
    base: dict[str, Any] = {
        "ts": round(now, 3),
        "time": ts_str,
        "hero": str(rec.get("hero") or ""),
        "version": str(rec.get("bot_version") or ""),
        "match_idx": int(rec.get("match_idx") or 0),
        "round_num": int(rec.get("round_num") or 0),
    }

    if ev == "live_start":
        return {
            **base,
            "tag": "SESSION",
            "level": "sig",
            "msg": (
                f"Live run started · v{rec.get('bot_version', '?')} · "
                f"{str(rec.get('hero', '?')).title()} on {rec.get('device', '?')}"
            ),
            "meta": {"device": rec.get("device"), "max_matches": rec.get("max_matches")},
        }
    if ev == "battle_log_assessment":
        out = str(rec.get("outcome") or "?").upper()
        summary = str(rec.get("summary_line") or "")
        p = rec.get("player") or {}
        o = rec.get("opponent") or {}
        if not summary:
            summary = (
                f"{out} | DPS {p.get('dps', 0)}v{o.get('dps', 0)} | "
                f"Val {p.get('items_value', 0)} | Def {p.get('armor', 0)}A/{p.get('blocked', 0)}B | "
                f"Focus: {rec.get('primary_bottleneck', '?')}"
            )
        return {
            **base,
            "tag": "STATS",
            "level": "ok" if out == "WIN" else "bad",
            "msg": summary,
            "meta": {
                "outcome": out,
                "dps": p.get("dps"),
                "opp_dps": o.get("dps"),
                "armor": p.get("armor"),
                "blocked": p.get("blocked"),
                "oos": p.get("out_of_stamina"),
                "bottleneck": rec.get("primary_bottleneck"),
                "is_match_end": bool(rec.get("is_match_end", False)),
            },
        }
    if ev == "round_watchdog_triggered":
        return {
            **base,
            "tag": "WATCHDOG",
            "level": "bad",
            "msg": (
                f"Round watchdog halted run · elapsed={rec.get('elapsed_s')}s "
                f"(limit={rec.get('limit_s')}s)"
            ),
            "meta": rec,
        }
    if ev == "extra_heart_used":
        return {
            **base,
            "tag": "BATTLE",
            "level": "warn",
            "msg": f"Revived with extra heart (uses before: {rec.get('uses_before')})",
        }
    if ev == "match_summary":
        out = str(rec.get("outcome") or "?").upper()
        return {
            **base,
            "tag": "REASSESS",
            "level": "ok" if out == "WIN" else "sig",
            "msg": (
                f"Match {rec.get('match_idx', '?')} ended: {out} · "
                f"completed={rec.get('matches_completed')} wins={rec.get('wins')}"
            ),
            "meta": rec,
        }
    if screen == "SHOP" and "turn" in rec:
        bought = rec.get("bought_names") or []
        bought_str = ", ".join(str(x) for x in bought) if bought else "none"
        return {
            **base,
            "tag": "BUY" if bought else "THINK",
            "level": "ok" if bought else "info",
            "msg": (
                f"T{rec.get('turn')} R{rec.get('round_num', '?')} Shop · "
                f"{rec.get('gold', 0)}g left · buys={rec.get('buys', 0)} [{bought_str}] · "
                f"sells={rec.get('sells', 0)} rr={rec.get('rerolls', 0)} · "
                f"board={rec.get('occupied_cells', 0)}/{rec.get('unlocked_cells', 0)} "
                f"wpn={rec.get('weapons_tracked', 0)} sb={rec.get('storage_blobs', 0)}"
            ),
            "meta": {
                "gold": rec.get("gold"),
                "buys": rec.get("buys"),
                "sells": rec.get("sells"),
                "rerolls": rec.get("rerolls"),
                "weapons_tracked": rec.get("weapons_tracked"),
                "occupied_cells": rec.get("occupied_cells"),
                "unlocked_cells": rec.get("unlocked_cells"),
                "storage_blobs": rec.get("storage_blobs"),
            },
        }
    if screen == "BATTLE":
        return {**base, "tag": "BATTLE", "level": "info", "msg": "Battle in progress..."}
    if screen in ("HOME", "HERO_SELECT", "POST_BATTLE", "MATCH_END", "POPUP"):
        act = rec.get("action") or ""
        suffix = f" -> {act}" if act else ""
        return {**base, "tag": "SCREEN", "level": "info", "msg": f"{screen}{suffix}"}
    if screen == "UNKNOWN":
        act = str(rec.get("action") or "")
        if not act or act == "unmatched_ocr":
            return None
        return {**base, "tag": "SCREEN", "level": "muted", "msg": f"Transition: {act}"}
    return None


def read_tail_thoughts(
    path: Path,
    *,
    limit: int = 60,
    allowed_tags: set[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Read up to the last `limit` normalized thought events and return `(events, end_offset)`.

    Seeks near EOF in binary mode so multi-MB `live_thoughts.jsonl` files load in O(limit) time,
    expanding the window only if filtering leaves fewer than `limit` events.
    """
    if not path.exists():
        return [], 0
    file_size = path.stat().st_size
    if file_size == 0:
        return [], 0

    def _parse_chunk(raw_bytes: bytes, *, drop_first_partial: bool) -> list[dict[str, Any]]:
        if drop_first_partial:
            nl = raw_bytes.find(b"\n")
            if nl == -1:
                return []
            raw_bytes = raw_bytes[nl + 1 :]
        out: list[dict[str, Any]] = []
        for raw in raw_bytes.decode("utf-8", errors="replace").splitlines():
            ev = parse_feed_line(raw)
            if ev is None:
                continue
            if allowed_tags and str(ev.get("tag", "")).upper() not in allowed_tags:
                continue
            # Collapse repeated identical BATTLE poll rows in legacy run_*.jsonl logs.
            if (
                out
                and ev.get("tag") == "BATTLE"
                and out[-1].get("tag") == "BATTLE"
                and ev.get("msg") == out[-1].get("msg")
            ):
                continue
            out.append(ev)
        return out

    window = file_size if limit <= 0 else min(file_size, max(65_536, limit * 1024))
    with path.open("rb") as fh:
        while True:
            start = max(0, file_size - window)
            fh.seek(start)
            chunk = fh.read(file_size - start)
            events = _parse_chunk(chunk, drop_first_partial=(start > 0))
            if start == 0 or (limit > 0 and len(events) >= limit):
                break
            window = min(file_size, window * 4)

    if limit > 0 and len(events) > limit:
        events = events[-limit:]
    return events, file_size


def format_thought_line(ev: dict[str, Any], *, ansi: bool = True) -> str:
    """Format one thought event as a crisp single-line string for terminal output."""
    t_str = str(ev.get("time") or "--:--:--")
    tag = str(ev.get("tag") or "THINK").upper()
    msg = str(ev.get("msg") or "")
    m_idx = int(ev.get("match_idx") or 0)
    r_num = int(ev.get("round_num") or 0)
    ctx = f"M{m_idx}R{r_num} " if (m_idx > 0 and r_num > 0) else (f"M{m_idx} " if m_idx > 0 else "")
    if not ansi:
        return f"[{t_str}] [{tag:<8}] {ctx}{msg}"
    color = _ANSI_TAG_COLORS.get(tag, "")
    return f"{_ANSI_DIM}{t_str}{_ANSI_RESET} {color}[{tag:<8}]{_ANSI_RESET} {ctx}{msg}"
