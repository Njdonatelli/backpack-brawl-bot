"""Human-in-the-loop teaching channel: notes, move labels, and live AVOID/PREFER item directives.

Nick sends input from the Game Boy PWA (`POST /api/feedback`). Entries append to
`runs/user_feedback.jsonl`. The live shop scorer applies active AVOID/PREFER directives on the
next shop turn, and every reassessment checkpoint lists new notes so the tuning agent acts on them.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from backpack_brawl_bot import __version__

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FEEDBACK_PATH = REPO_ROOT / "runs" / "user_feedback.jsonl"

# `bad` / `good` label the move in the current round; `avoid` / `prefer` / `clear` steer the live
# shop scorer per item; `note` is free text for the tuning agent; `rule` is a game-mechanic fact.
VALID_KINDS = frozenset({"note", "bad", "good", "avoid", "prefer", "clear", "rule"})
DIRECTIVE_KINDS = frozenset({"avoid", "prefer", "clear"})
MAX_TEXT_LEN = 600
AVOID_SCORE = -25.0
PREFER_BONUS = 15.0

_write_lock = threading.Lock()


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").replace("’", "'").split())


def record_feedback(
    kind: str,
    text: str,
    *,
    item: str | None = None,
    context: dict[str, Any] | None = None,
    path: Path = DEFAULT_FEEDBACK_PATH,
) -> dict[str, Any]:
    """Validate and append one feedback entry; return the stored record."""
    k = (kind or "note").strip().lower()
    if k not in VALID_KINDS:
        raise ValueError(f"unknown feedback kind '{kind}' (valid: {sorted(VALID_KINDS)})")
    body = " ".join(str(text or "").split())[:MAX_TEXT_LEN]
    item_s = " ".join(str(item or "").split())[:80] or None
    if k in DIRECTIVE_KINDS and not item_s:
        item_s = body[:80] or None
    if k in DIRECTIVE_KINDS and (item_s is None or len(_norm(item_s)) < 3):
        raise ValueError(f"'{k}' needs an item name of 3+ characters")
    if k not in DIRECTIVE_KINDS and not body:
        raise ValueError("feedback text is empty")

    now = time.time()
    ctx = context or {}
    rec: dict[str, Any] = {
        "ts": round(now, 3),
        "time": datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"),
        "kind": k,
        "text": body,
        "item": item_s,
        "match_idx": ctx.get("match_idx"),
        "round_num": ctx.get("round_num"),
        "bot_version": ctx.get("version") or __version__,
        "last_event": ctx.get("last_event"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with _write_lock, path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def read_feedback(
    path: Path = DEFAULT_FEEDBACK_PATH,
    *,
    since_ts: float | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return feedback entries (oldest first), optionally filtered by `since_ts` and tail `limit`."""
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            if since_ts is not None and float(rec.get("ts") or 0.0) < since_ts:
                continue
            out.append(rec)
    return out[-limit:] if limit else out


@dataclass(frozen=True)
class ItemDirectives:
    """Active per-item steering, latest entry per item wins (`clear` removes it)."""

    avoid: frozenset[str]
    prefer: frozenset[str]

    def delta_for(self, label: str, *, hero: str | None = None) -> tuple[float, str | None]:
        """Return `(score_delta, reason)` for a shop label; AVOID beats PREFER.

        Respects hero-scoped directives (e.g. 'enoch does not need bananas' only applies to Enoch,
        never blocking Ronan's Bananas).
        """
        low = _norm(label)
        if not low:
            return 0.0, None
        hero_low = (hero or "").strip().lower()
        _known_heroes = ("ronan", "enoch", "chana", "nymphedora", "buzz", "harkon", "sage", "tink", "celeste", "morrow", "skara")

        def _hero_matches(key: str) -> bool:
            if not hero_low:
                return True
            mentioned = [h for h in _known_heroes if h in key]
            return (not mentioned) or (hero_low in mentioned)

        for key in self.avoid:
            if not _hero_matches(key):
                continue
            if key in low or low in key:
                return AVOID_SCORE, f"nick_avoid({key},{AVOID_SCORE:+.0f})"
        for key in self.prefer:
            if not _hero_matches(key):
                continue
            if key in low or low in key:
                return PREFER_BONUS, f"nick_prefer({key},{PREFER_BONUS:+.0f})"
        return 0.0, None


def build_item_directives(entries: list[dict[str, Any]]) -> ItemDirectives:
    """Fold feedback entries into the active AVOID/PREFER sets."""
    state: dict[str, str] = {}
    for rec in entries:
        kind = str(rec.get("kind") or "")
        if kind not in DIRECTIVE_KINDS:
            continue
        key = _norm(str(rec.get("item") or rec.get("text") or ""))
        if len(key) < 3:
            continue
        if kind == "clear":
            state.pop(key, None)
        else:
            state[key] = kind
    return ItemDirectives(
        avoid=frozenset(k for k, v in state.items() if v == "avoid"),
        prefer=frozenset(k for k, v in state.items() if v == "prefer"),
    )


class DirectiveCache:
    """mtime-cached loader so the live shop loop can poll directives every turn for ~0 cost."""

    def __init__(self, path: Path = DEFAULT_FEEDBACK_PATH) -> None:
        self._path = path
        self._mtime: float | None = None
        self._directives = ItemDirectives(avoid=frozenset(), prefer=frozenset())

    def get(self) -> ItemDirectives:
        try:
            mtime = self._path.stat().st_mtime
        except OSError:
            return self._directives
        if mtime != self._mtime:
            self._mtime = mtime
            self._directives = build_item_directives(read_feedback(self._path))
        return self._directives


_DEFAULT_CACHE = DirectiveCache()


def item_directive_delta(label: str, *, hero: str | None = None) -> tuple[float, str | None]:
    """Score delta Nick's active AVOID/PREFER directives assign to a shop item label."""
    return _DEFAULT_CACHE.get().delta_for(label, hero=hero)


def summarize_feedback_for_report(
    path: Path = DEFAULT_FEEDBACK_PATH,
    *,
    since_ts: float | None = None,
    limit: int = 12,
) -> list[str]:
    """One-line strings of recent feedback for the reassessment summary."""
    lines: list[str] = []
    for rec in read_feedback(path, since_ts=since_ts, limit=limit):
        ctx = ""
        if rec.get("match_idx") and rec.get("round_num"):
            ctx = f"M{rec['match_idx']}R{rec['round_num']} "
        item = f" [{rec['item']}]" if rec.get("item") else ""
        lines.append(f"{rec.get('time', '')} {ctx}{str(rec.get('kind', '')).upper()}{item}: {rec.get('text', '')}".strip())
    return lines
