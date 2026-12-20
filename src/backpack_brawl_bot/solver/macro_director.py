"""Bounded Gemini 4 Neon Medium macro-strategist layer (RESHAPE architecture).

Strictly scoped to 3-4 high-leverage macro calls per match:
Relic (R5), Unique (R8), Boon (R11), and at most 1 post-loss mid-game audit (R7+).
Grounded in exact `Catalog` rows + recipes, post-validated deterministically,
and silently falls back to deterministic `hero_strategy.py` on any error.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import ItemDef

INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
API_REVISION = "2026-05-20"
DEFAULT_MACRO_MODEL = "gemini-4-neon"
DEFAULT_OAUTH_MODEL = "gemini-4-neon-low"
DEFAULT_THINKING_LEVEL = "medium"
MAX_CALLS_PER_MATCH = 4
DEFAULT_TIMEOUT_S = 20.0
DEFAULT_OAUTH_TIMEOUT_S = 35.0
MAX_PRIORITY_BONUS = 4.0

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_SECRET_RE = re.compile(r"AIza[0-9A-Za-z_\-]{20,}|AQ\.[A-Za-z0-9_\-\.]{20,}|sk-[A-Za-z0-9_\-]{20,}")
PROTECTED_RARITIES: frozenset[str] = frozenset(
    {"rare", "epic", "legendary", "mythic", "unique", "special", "relic"}
)
PROTECTED_BOARD_TOKENS: tuple[str, ...] = (
    "shield", "buckler", "aegis", "armor", "belt", "banana", "clover",
)
DORF_MINERAL_TOKENS: tuple[str, ...] = (
    "ore", "coal", "rock", "pebble", "boulder", "stone", "crystal",
    "gem", "amethyst", "mineral", "silver_sand", "sheet_metal", "scrap_metal", "ingot",
)
DIRECTIVE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "relic_or_boon_pick": {"type": ["string", "null"]},
        "force_sell_board_ids": {"type": "array", "items": {"type": "string"}},
        "upgrade_replace_ids": {"type": "array", "items": {"type": "string"}},
        "priority_tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["relic_or_boon_pick", "force_sell_board_ids", "upgrade_replace_ids", "priority_tags"],
}
SYSTEM_INSTRUCTION = (
    "You are a Backpack Brawl macro strategist. Use ONLY exact item ids present in the "
    "grounded_catalog or candidates provided in the prompt. Never invent item IDs. Only list "
    "current board_item_ids in force_sell_board_ids or upgrade_replace_ids. Set "
    "relic_or_boon_pick to null when candidates is empty. Never recommend selling Rare, Epic, "
    "Legendary, Mythic, Unique, Relic, or Special gear, bags, core shields/armor/bananas/clovers, "
    "or any Dorf ore/mineral/crystal/sand. Output strict JSON matching the schema."
)

MacroKind = Literal["relic", "unique", "boon", "midgame_audit"]


@dataclass(frozen=True)
class MacroCandidate:
    """One visible Relic, Unique, or Boon choice presented to the macro director."""

    id: str
    name: str
    text: str = ""


@dataclass(frozen=True)
class MacroDirective:
    """Validated, catalog-grounded macro directive safe for deterministic consumers."""

    kind: MacroKind
    relic_or_boon_pick: str | None = None
    force_sell_board_ids: tuple[str, ...] = ()
    upgrade_replace_ids: tuple[str, ...] = ()
    priority_tags: tuple[str, ...] = ()
    round_num: int = 0
    latency_s: float = 0.0


def _redact(text: str, secret: str = "") -> str:
    cleaned = text.replace(secret, "[REDACTED]") if secret else text
    return _SECRET_RE.sub("[REDACTED]", cleaned)


def _read_hkcu_env(name: str) -> str:
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            val, _ = winreg.QueryValueEx(key, name)
            return str(val).strip()
    except (ImportError, OSError):
        return ""


def _read_env_or_hkcu(name: str) -> str:
    val = os.environ.get(name, "").strip()
    return val if val else _read_hkcu_env(name)


def _item_mechanics(item: ItemDef) -> list[str]:
    mechs: list[str] = list(item.tags[:4])
    checks = (
        ("armor_gain", "armor"), ("thorns_gain", "thorns"), ("heal_amount", "heal"),
        ("poison_apply", "poison"), ("burn_apply", "burn"), ("curse_apply", "curse"),
        ("bleed_apply", "bleed"), ("lifesteal_gain", "lifesteal"),
    )
    for attr, label in checks:
        if float(getattr(item, attr, 0.0) or 0.0) > 0.0 and label not in mechs:
            mechs.append(label)
    return mechs[:6]


def _recipes_by_ingredient(catalog: Catalog) -> dict[str, list[str]]:
    by_ing: dict[str, set[str]] = {}
    for rec in catalog.recipes.values():
        for ing in rec.ingredients:
            by_ing.setdefault(ing, set()).add(rec.result_id)
    return {k: sorted(v)[:4] for k, v in by_ing.items()}


def build_grounded_prompt(
    *,
    kind: MacroKind,
    hero: str,
    round_num: int,
    gold: int,
    lives: int,
    board_item_ids: Sequence[str],
    storage_item_ids: Sequence[str],
    recent_battle: dict[str, Any] | None,
    candidates: Sequence[MacroCandidate],
    catalog: Catalog,
) -> str:
    """Build compact catalog-grounded prompt containing only visible items and recipes."""
    recipes_idx = _recipes_by_ingredient(catalog)
    visible_ids = list(dict.fromkeys(
        list(board_item_ids) + list(storage_item_ids) + [c.id for c in candidates if c.id in catalog.items]
    ))
    catalog_rows: list[dict[str, Any]] = []
    for iid in visible_ids:
        entry = catalog.items.get(iid)
        if entry is None:
            continue
        row: dict[str, Any] = {
            "id": iid, "name": entry.name, "rarity": entry.rarity,
            "cost": entry.cost, "hero": entry.hero, "mechanics": _item_mechanics(entry),
        }
        if iid in recipes_idx:
            row["crafts_into"] = recipes_idx[iid]
        catalog_rows.append(row)

    payload = {
        "hero": hero.lower(), "round_num": int(round_num), "gold": int(gold), "lives": int(lives),
        "kind": kind, "board_item_ids": list(board_item_ids), "storage_item_ids": list(storage_item_ids),
        "recent_battle": recent_battle or {},
        "candidates": [{"id": c.id, "name": c.name, "text": c.text[:220]} for c in candidates],
        "grounded_catalog": catalog_rows,
    }
    return (
        "Analyze this Backpack Brawl macro state and return the bounded JSON directive.\n"
        + json.dumps(payload, separators=(",", ":"))
    )


def is_protected_sell(item_id: str, hero: str, catalog: Catalog) -> bool:
    """Return True if an item must NEVER be forced-sold by a macro directive."""
    entry = catalog.items.get(item_id)
    if entry is None or entry.is_bag:
        return True
    if entry.rarity.strip().lower() in PROTECTED_RARITIES:
        return True
    low = item_id.lower()
    if any(tok in low for tok in PROTECTED_BOARD_TOKENS):
        return True
    return hero.strip().lower() == "dorf" and any(tok in low for tok in DORF_MINERAL_TOKENS)


def _clean_str_list(val: Any) -> list[str] | None:
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        return None
    return [x.strip() for x in val if x.strip()]


def sanitize_directive(
    raw: Any,
    *,
    hero: str,
    catalog: Catalog,
    board_item_ids: Sequence[str],
    candidate_ids: Sequence[str],
    kind: MacroKind = "midgame_audit",
    allow_non_catalog_candidates: bool = False,
    round_num: int = 0,
    latency_s: float = 0.0,
) -> MacroDirective | None:
    """Deterministically validate and strip unsafe or hallucinated fields from raw model JSON."""
    if not isinstance(raw, dict):
        return None
    req_keys = ("relic_or_boon_pick", "force_sell_board_ids", "upgrade_replace_ids", "priority_tags")
    if any(k not in raw for k in req_keys):
        return None

    raw_pick = raw["relic_or_boon_pick"]
    if raw_pick is not None and not isinstance(raw_pick, str):
        return None

    cand_set = set(candidate_ids)
    board_set = set(board_item_ids)
    clean_pick: str | None = None
    if (
        cand_set
        and isinstance(raw_pick, str)
        and raw_pick in cand_set
        and (allow_non_catalog_candidates or raw_pick in catalog.items)
    ):
        clean_pick = raw_pick

    raw_sells = _clean_str_list(raw["force_sell_board_ids"])
    raw_upgrades = _clean_str_list(raw["upgrade_replace_ids"])
    raw_tags = _clean_str_list(raw["priority_tags"])
    if raw_sells is None or raw_upgrades is None or raw_tags is None:
        return None

    safe_sells = tuple(
        dict.fromkeys(
            iid
            for iid in raw_sells
            if iid in catalog.items and iid in board_set and not is_protected_sell(iid, hero, catalog)
        )
    )
    safe_upgrades = tuple(
        dict.fromkeys(iid for iid in raw_upgrades if iid in catalog.items and iid in board_set)
    )
    safe_tags = tuple(dict.fromkeys(t.lower() for t in raw_tags[:8]))
    return MacroDirective(
        kind=kind, relic_or_boon_pick=clean_pick, force_sell_board_ids=safe_sells,
        upgrade_replace_ids=safe_upgrades, priority_tags=safe_tags,
        round_num=int(round_num), latency_s=latency_s,
    )


def priority_score_bonus(
    *,
    item_id: str | None,
    item_text: str,
    directive: MacroDirective | None,
    catalog: Catalog,
    base_score: float,
    base_reason: str,
) -> tuple[float, str | None]:
    """Return a bounded mild tie-break bonus (<= +4.0); never overrides stamina_cap or hard-avoid."""
    if directive is None or not directive.priority_tags:
        return 0.0, None
    if base_score <= -15.0 or "stamina_cap" in base_reason.lower():
        return 0.0, None

    tokens: set[str] = set(re.findall(r"[a-z0-9]+", item_text.lower()))
    if item_id and item_id in catalog.items:
        item_def = catalog.items[item_id]
        tokens.update(t.lower() for t in item_def.tags)
        tokens.update(_item_mechanics(item_def))
        tokens.update(re.findall(r"[a-z0-9]+", item_def.id.lower()))

    matched = [
        tag
        for tag in directive.priority_tags
        if any(p in tokens for p in re.split(r"[^a-z0-9]+", tag.lower()) if len(p) >= 3)
    ]
    if not matched:
        return 0.0, None
    return min(MAX_PRIORITY_BONUS, 2.0 * len(matched)), f"macro:{'+'.join(matched[:2])}"


def _step_model_text(step: Any) -> str:
    if not isinstance(step, dict) or step.get("type") != "model_output":
        return ""
    return "".join(
        p["text"]
        for p in (step.get("content") or [])
        if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
    ).strip()


def _extract_interactions_text(raw: dict[str, Any]) -> str:
    steps = raw.get("steps")
    if isinstance(steps, list):
        for step in reversed(steps):
            text = _step_model_text(step)
            if text:
                return text
    if isinstance(raw.get("output_text"), str) and raw["output_text"].strip():
        return raw["output_text"].strip()
    raise ValueError("Missing model_output text in Interactions API response")


def _post_interactions_once(
    req: urllib.request.Request,
    timeout_s: float,
    urlopen_fn: Callable[..., Any],
) -> tuple[dict[str, Any], float]:
    t0 = time.monotonic()
    with urlopen_fn(req, timeout=timeout_s) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    parsed = json.loads(_extract_interactions_text(raw))
    return parsed, round(time.monotonic() - t0, 3)


def _read_http_error(exc: urllib.error.HTTPError, secret: str) -> str:
    try:
        err_body = exc.read().decode("utf-8", errors="replace")[:260]
    except OSError:
        err_body = ""
    return _redact(f"HTTP {exc.code}: {err_body}", secret=secret)


def _call_interactions_with_retries(
    req: urllib.request.Request,
    *,
    api_key: str,
    timeout_s: float,
    max_429_retries: int,
    urlopen_fn: Callable[..., Any],
    sleep_fn: Callable[[float], None],
) -> tuple[dict[str, Any] | None, float, str | None, bool]:
    """Execute Interactions POST with transient 429 retry; returns (parsed, lat, err, fatal)."""
    for attempt in range(max_429_retries + 1):
        try:
            parsed, lat_s = _post_interactions_once(req, timeout_s, urlopen_fn)
            return parsed, lat_s, None, False
        except urllib.error.HTTPError as exc:
            safe_err = _read_http_error(exc, api_key)
            is_daily_rpd = exc.code == 429 and "per day" in safe_err.lower()
            if exc.code == 429 and not is_daily_rpd and attempt < max_429_retries:
                sleep_fn(float(2 ** (attempt + 1)))
                continue
            fatal = exc.code in (401, 402, 403) or is_daily_rpd
            return None, 0.0, safe_err, fatal
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            return None, 0.0, _redact(str(exc), secret=api_key), False
    return None, 0.0, "Gemini request exhausted retries", False


def _call_agy_oauth(
    prompt: str,
    *,
    model: str,
    timeout_s: float,
    agy_cmd: str = "agy",
    run_fn: Callable[..., Any] = subprocess.run,
) -> tuple[dict[str, Any] | None, float, str | None, bool]:
    """Run one structured JSON macro call via Antigravity OAuth (`agy` CLI).

    Returns `(parsed_dict, latency_s, error_msg, fatal)` matching `_call_interactions_with_retries`.
    """
    schema_path: Path | None = None
    t0 = time.monotonic()
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", prefix="bbb_macro_schema_", delete=False, encoding="utf-8"
        ) as fh:
            json.dump(DIRECTIVE_SCHEMA, fh)
            schema_path = Path(fh.name)

        full_prompt = f"{SYSTEM_INSTRUCTION}\n\n{prompt}"
        cmd = [
            agy_cmd,
            "--model",
            model,
            "--output-format",
            "json",
            "--json-schema",
            str(schema_path),
            "--disable-slash-commands",
            "--print-timeout",
            f"{max(5, int(timeout_s))}s",
            "-p",
            full_prompt,
        ]
        cp = run_fn(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout_s) + 10.0,
            check=False,
        )
        lat_s = max(0.0, time.monotonic() - t0)
        stdout = str(getattr(cp, "stdout", "") or "").strip()
        stderr = str(getattr(cp, "stderr", "") or "").strip()
        if int(getattr(cp, "returncode", 1)) != 0:
            err_txt = _redact((stderr or stdout or f"agy exited {cp.returncode}")[:300])
            low_err = err_txt.lower()
            fatal = any(
                tok in low_err
                for tok in ("resource_exhausted", "quota", "429", "unauthenticated", "login", "sign in")
            )
            return None, lat_s, err_txt, fatal
        if not stdout:
            return None, lat_s, "agy returned empty stdout", False
        envelope = json.loads(stdout)
        if not isinstance(envelope, dict):
            return None, lat_s, "agy JSON envelope is not an object", False
        if isinstance(envelope.get("structured_output"), dict):
            return envelope["structured_output"], lat_s, None, False
        resp_txt = str(envelope.get("response") or "").strip()
        if resp_txt:
            parsed = json.loads(resp_txt)
            if isinstance(parsed, dict):
                return parsed, lat_s, None, False
        return None, lat_s, "agy JSON envelope missing structured_output", False
    except FileNotFoundError:
        return None, 0.0, f"agy CLI not found ({agy_cmd})", True
    except (subprocess.TimeoutExpired, TimeoutError):
        return None, max(0.0, time.monotonic() - t0), "agy OAuth call timed out", False
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return None, max(0.0, time.monotonic() - t0), _redact(str(exc)), False
    finally:
        if schema_path is not None:
            try:
                schema_path.unlink(missing_ok=True)
            except OSError:
                pass


class MacroDirector:
    """Opt-in Gemini 4 Neon macro strategist (Antigravity OAuth or API key) with silent fallback."""

    def __init__(
        self,
        catalog: Catalog,
        *,
        api_key: str = "",
        backend: Literal["api", "oauth"] = "api",
        model: str = DEFAULT_MACRO_MODEL,
        thinking_level: str = DEFAULT_THINKING_LEVEL,
        max_calls_per_match: int = MAX_CALLS_PER_MATCH,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_429_retries: int = 2,
        urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
        sleep_fn: Callable[[float], None] = time.sleep,
        agy_cmd: str = "agy",
        subprocess_run_fn: Callable[..., Any] = subprocess.run,
    ) -> None:
        self._catalog = catalog
        self._api_key = api_key.strip()
        self.backend: Literal["api", "oauth"] = backend
        self.model = model
        self.thinking_level = thinking_level
        self.max_calls_per_match = max(1, int(max_calls_per_match))
        self.timeout_s = float(timeout_s)
        self._max_429_retries = max(0, int(max_429_retries))
        self._urlopen = urlopen_fn
        self._sleep = sleep_fn
        self._agy_cmd = agy_cmd
        self._subprocess_run = subprocess_run_fn
        self.calls_used: int = 0
        self.audit_used: bool = False
        self._disabled_for_match: bool = False
        self.last_error: str | None = None

    @classmethod
    def from_env(cls, catalog: Catalog) -> MacroDirector | None:
        """Create a MacroDirector when opt-in BBB_MACRO_DIRECTOR=1 is set.

        Supports `BBB_MACRO_BACKEND=oauth` (Antigravity OAuth via `agy` CLI, no API key needed)
        or `BBB_MACRO_BACKEND=api` (default legacy mode using `GEMINI_API_KEY`).
        """
        if _read_env_or_hkcu("BBB_MACRO_DIRECTOR").lower() not in _TRUTHY_ENV:
            return None
        raw_backend = _read_env_or_hkcu("BBB_MACRO_BACKEND").lower()
        if raw_backend in ("oauth", "agy"):
            agy_bin = shutil.which("agy")
            if not agy_bin:
                return None
            model = _read_env_or_hkcu("BBB_MACRO_MODEL") or DEFAULT_OAUTH_MODEL
            thinking = _read_env_or_hkcu("BBB_MACRO_THINKING") or DEFAULT_THINKING_LEVEL
            return cls(
                catalog=catalog,
                backend="oauth",
                model=model,
                thinking_level=thinking,
                timeout_s=DEFAULT_OAUTH_TIMEOUT_S,
                agy_cmd=agy_bin,
            )
        key = _read_env_or_hkcu("GEMINI_API_KEY")
        if not key:
            return None
        model = _read_env_or_hkcu("BBB_MACRO_MODEL") or DEFAULT_MACRO_MODEL
        thinking = _read_env_or_hkcu("BBB_MACRO_THINKING") or DEFAULT_THINKING_LEVEL
        return cls(catalog=catalog, api_key=key, backend="api", model=model, thinking_level=thinking)

    def reset_match(self) -> None:
        """Reset per-match call budget and circuit breaker at new match start."""
        self.calls_used = 0
        self.audit_used = False
        self._disabled_for_match = False
        self.last_error = None

    def _build_request(self, prompt: str) -> urllib.request.Request:
        if not INTERACTIONS_URL.startswith("https://"):
            raise ValueError("INTERACTIONS_URL must use https://")
        body: dict[str, Any] = {
            "model": self.model, "input": prompt, "system_instruction": SYSTEM_INSTRUCTION,
            "store": False, "generation_config": {"thinking_level": self.thinking_level},
            "response_format": {"type": "text", "mime_type": "application/json", "schema": DIRECTIVE_SCHEMA},
        }
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "x-goog-api-key": self._api_key,
            "Api-Revision": API_REVISION,
        }
        return urllib.request.Request(INTERACTIONS_URL, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")

    def _call_api(self, prompt: str) -> tuple[dict[str, Any], float] | None:
        if self._disabled_for_match:
            return None
        if self.backend == "oauth":
            parsed, lat_s, err, fatal = _call_agy_oauth(
                prompt,
                model=self.model,
                timeout_s=self.timeout_s,
                agy_cmd=self._agy_cmd,
                run_fn=self._subprocess_run,
            )
            if fatal:
                self._disabled_for_match = True
            self.last_error = err
            return (parsed, lat_s) if parsed is not None else None
        if not self._api_key:
            self.last_error = self.last_error or "Missing GEMINI_API_KEY"
            return None
        parsed, lat_s, err, fatal = _call_interactions_with_retries(
            self._build_request(prompt),
            api_key=self._api_key,
            timeout_s=self.timeout_s,
            max_429_retries=self._max_429_retries,
            urlopen_fn=self._urlopen,
            sleep_fn=self._sleep,
        )
        if fatal:
            self._disabled_for_match = True
        self.last_error = err
        return (parsed, lat_s) if parsed is not None else None

    def _run_directive_call(
        self, *, kind: MacroKind, hero: str, round_num: int, gold: int, lives: int,
        board_item_ids: Sequence[str], storage_item_ids: Sequence[str],
        candidates: Sequence[MacroCandidate], recent_battle: dict[str, Any] | None,
        allow_non_catalog_candidates: bool,
    ) -> MacroDirective | None:
        prompt = build_grounded_prompt(
            kind=kind, hero=hero, round_num=round_num, gold=gold, lives=lives,
            board_item_ids=board_item_ids, storage_item_ids=storage_item_ids,
            recent_battle=recent_battle, candidates=candidates, catalog=self._catalog,
        )
        self.calls_used += 1
        res = self._call_api(prompt)
        if res is None:
            return None
        raw, lat_s = res
        return sanitize_directive(
            raw, hero=hero, catalog=self._catalog, board_item_ids=board_item_ids,
            candidate_ids=[c.id for c in candidates], kind=kind,
            allow_non_catalog_candidates=allow_non_catalog_candidates,
            round_num=round_num, latency_s=lat_s,
        )

    def advise_choice(
        self, *, kind: Literal["relic", "unique", "boon"], hero: str, round_num: int, gold: int, lives: int,
        board_item_ids: Sequence[str], storage_item_ids: Sequence[str],
        candidates: Sequence[MacroCandidate], recent_battle: dict[str, Any] | None = None,
        allow_non_catalog_candidates: bool = False,
    ) -> MacroDirective | None:
        """Advise on a Relic, Unique, or Boon modal within the per-match cadence budget."""
        if self._disabled_for_match or self.calls_used >= self.max_calls_per_match or not candidates:
            return None
        return self._run_directive_call(
            kind=kind, hero=hero, round_num=round_num, gold=gold, lives=lives,
            board_item_ids=board_item_ids, storage_item_ids=storage_item_ids,
            candidates=candidates, recent_battle=recent_battle,
            allow_non_catalog_candidates=allow_non_catalog_candidates,
        )

    def advise_midgame_audit(
        self, *, hero: str, round_num: int, gold: int, lives: int,
        board_item_ids: Sequence[str], storage_item_ids: Sequence[str],
        recent_battle: dict[str, Any] | None,
    ) -> MacroDirective | None:
        """Run at most 1 post-loss mid-game audit per match at round >= 7."""
        if self._disabled_for_match or self.audit_used or self.calls_used >= self.max_calls_per_match:
            return None
        if int(round_num) < 7 or str((recent_battle or {}).get("outcome") or "").upper() != "LOSS":
            return None
        self.audit_used = True
        return self._run_directive_call(
            kind="midgame_audit", hero=hero, round_num=round_num, gold=gold, lives=lives,
            board_item_ids=board_item_ids, storage_item_ids=storage_item_ids,
            candidates=(), recent_battle=recent_battle, allow_non_catalog_candidates=False,
        )
