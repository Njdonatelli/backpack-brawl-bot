"""Automatic account unlock registry and post-unlock catalog/synergy recalculation.

Tracks newly unlocked items and Relics discovered during live gameplay (shop tooltips,
Relic/Unique modals, chest reveals, or S8+ collection sweeps), persists them atomically
into `data/unlocked_catalog.json` and `data/unlocked_relics.json`, invalidates runtime
synergy caches immediately, and recompiles `data/catalog_compiled.json` plus the
Season 8 account synergy matrices (`data/synergy_matrix_s8_account.json` and
`docs/synergy_matrix_s8_account.md`).
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.catalog_builder import load_full_catalog, slugify_name
from backpack_brawl_bot.models.catalog_compiler import (
    clear_compiled_catalog_cache,
    compile_catalog_artifact,
    load_compiled_catalog,
)
from backpack_brawl_bot.models.schemas import ItemDef

logger = logging.getLogger(__name__)

_REPO_ROOT: Path = Path(__file__).resolve().parents[3]
_LEVEL_RE = re.compile(r"\blevel\s*(\d{1,2})\b", re.IGNORECASE)
_UNLOCK_SIGNAL_WORDS: tuple[str, ...] = (
    "new",
    "new!",
    "unlocked",
    "unlock",
    "found",
    "relic",
    "unique",
    "level ",
    "/",
)


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + replace to avoid partial reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_text_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via temp file + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def extract_level_from_texts(texts: Sequence[str] | str | None) -> int | None:
    """Extract an item or relic `Level N` integer from tooltip/modal OCR lines."""
    if not texts:
        return None
    joined = texts if isinstance(texts, str) else " ".join(str(t) for t in texts if t)
    m = _LEVEL_RE.search(joined)
    if not m:
        return None
    lvl = int(m.group(1))
    return lvl if 1 <= lvl <= 50 else None


@dataclass(frozen=True)
class UnlockRegistrationResult:
    """Outcome of attempting to register one observed unlocked item or Relic."""

    changed: bool
    was_new: bool
    level_updated: bool
    kind: str  # "item", "relic", or "ignored"
    item_id: str = ""
    item_name: str = ""
    level: int | None = None
    source: str = ""


@dataclass(frozen=True)
class SynergyRecalculationReport:
    """Summary emitted after recompiling the catalog and recalculating Season 8 synergies."""

    catalog_items: int
    catalog_recipes: int
    catalog_multi_recipes: int
    synergy_enriched_items: int
    graph_nodes: int
    graph_edges: int
    unlocked_relics_count: int
    unlocked_items_count: int
    registered_unlocks: tuple[str, ...] = ()
    top_pair_changes: dict[str, tuple[str, str]] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    json_path: str = ""
    md_path: str = ""


class AccountCollectionRegistry:
    """Thread-safe live unlock registry backed by `data/unlocked_catalog.json` & `data/unlocked_relics.json`."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root: Path = Path(repo_root).resolve() if repo_root is not None else _REPO_ROOT
        self.items_path: Path = self.repo_root / "data" / "unlocked_catalog.json"
        self.relics_path: Path = self.repo_root / "data" / "unlocked_relics.json"
        self.synergy_json_path: Path = self.repo_root / "data" / "synergy_matrix_s8_account.json"
        self.synergy_md_path: Path = self.repo_root / "docs" / "synergy_matrix_s8_account.md"

        self._lock = threading.Lock()
        self._loaded: bool = False
        self._items_mtime_ns: int = -1
        self._relics_mtime_ns: int = -1

        self._known_item_levels: dict[str, int] = {}
        self._known_relic_levels: dict[str, int] = {}
        self._dirty_items: bool = False
        self._dirty_relics: bool = False
        self._pending_unlocks: list[str] = []

    @property
    def has_pending_recalculation(self) -> bool:
        """Return True if any unlock was registered since the last synergy recalculation."""
        with self._lock:
            return self._dirty_items or self._dirty_relics

    @property
    def pending_unlocks(self) -> tuple[str, ...]:
        """Return newly registered item/relic IDs awaiting recalculation."""
        with self._lock:
            return tuple(self._pending_unlocks)

    def _ensure_loaded_locked(self) -> None:
        items_mtime = self.items_path.stat().st_mtime_ns if self.items_path.is_file() else -1
        relics_mtime = self.relics_path.stat().st_mtime_ns if self.relics_path.is_file() else -1
        if (
            self._loaded
            and items_mtime == self._items_mtime_ns
            and relics_mtime == self._relics_mtime_ns
        ):
            return

        item_levels: dict[str, int] = {}
        if self.items_path.is_file():
            try:
                raw_items = json.loads(self.items_path.read_text(encoding="utf-8"))
                if isinstance(raw_items, list):
                    for row in raw_items:
                        if not isinstance(row, dict):
                            continue
                        raw_id = str(row.get("id") or "").strip().lower()
                        if not raw_id and row.get("name"):
                            raw_id = slugify_name(str(row["name"]))
                        if not raw_id:
                            continue
                        lvl = int(row.get("level") or 0)
                        if raw_id not in item_levels or lvl > item_levels[raw_id]:
                            item_levels[raw_id] = lvl
            except (OSError, json.JSONDecodeError, ValueError):
                logger.warning("Failed reading %s while refreshing unlock cache", self.items_path)

        relic_levels: dict[str, int] = {}
        if self.relics_path.is_file():
            try:
                raw_relics = json.loads(self.relics_path.read_text(encoding="utf-8"))
                if isinstance(raw_relics, dict):
                    for rid in raw_relics.get("unlocked_ids") or ():
                        slug = str(rid).strip().lower()
                        if slug:
                            relic_levels.setdefault(slug, 0)
                    for entry in raw_relics.get("unlocked") or ():
                        if isinstance(entry, dict):
                            slug = str(entry.get("id") or "").strip().lower()
                            if slug:
                                lvl = int(entry.get("level") or 0)
                                relic_levels[slug] = max(relic_levels.get(slug, 0), lvl)
            except (OSError, json.JSONDecodeError, ValueError):
                logger.warning("Failed reading %s while refreshing relic cache", self.relics_path)

        self._known_item_levels = item_levels
        self._known_relic_levels = relic_levels
        self._items_mtime_ns = items_mtime
        self._relics_mtime_ns = relics_mtime
        self._loaded = True

    def _resolve_catalog_item(self, name_or_id: str, catalog: Catalog) -> ItemDef | None:
        raw = str(name_or_id or "").strip()
        if not raw or raw.lower() in ("unknown", "none", "n/a"):
            return None
        low = raw.lower()
        if low in catalog.items:
            return catalog.items[low]
        slug = slugify_name(raw)
        if slug and slug in catalog.items:
            return catalog.items[slug]
        for item in catalog.items.values():
            if item.name.strip().lower() == low:
                return item
        return None

    def _get_catalog(self, catalog: Catalog | None) -> Catalog:
        if catalog is not None:
            return catalog
        compiled = load_compiled_catalog(
            self.repo_root / "data" / "catalog_compiled.json",
            allow_stale=True,
        )
        if compiled is not None:
            return compiled
        return load_full_catalog(use_compiled=False)

    def _invalidate_live_relic_caches(self) -> None:
        """Immediately invalidate in-memory Relic synergy caches so live runs use new unlocks."""
        try:
            from backpack_brawl_bot.synergy_engine.relic_unique import clear_relic_unique_cache

            clear_relic_unique_cache()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipping relic_unique cache clear: %s", exc)
        try:
            from backpack_brawl_bot.solver import hero_strategy

            hero_strategy._HERO_RELIC_POOL_SCORES_CACHE.clear()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipping hero_strategy relic cache clear: %s", exc)

    def register_observed_item(
        self,
        name_or_id: str,
        *,
        catalog: Catalog | None = None,
        level: int | None = None,
        hero_hint: str | None = None,
        source: str = "live",
        recalculate: bool = False,
    ) -> UnlockRegistrationResult:
        """Register an observed unlocked item or Relic; fast O(1) no-op if already recorded."""
        cat = self._get_catalog(catalog)
        item = self._resolve_catalog_item(name_or_id, cat)
        if item is None:
            return UnlockRegistrationResult(
                changed=False,
                was_new=False,
                level_updated=False,
                kind="ignored",
                source=source,
            )

        is_relic = item.rarity.strip().lower() == "relic"
        norm_level = int(level) if level is not None and 1 <= int(level) <= 50 else None

        with self._lock:
            self._ensure_loaded_locked()
            known_map = self._known_relic_levels if is_relic else self._known_item_levels
            prev_lvl = known_map.get(item.id)
            if prev_lvl is not None and (norm_level is None or norm_level <= prev_lvl):
                return UnlockRegistrationResult(
                    changed=False,
                    was_new=False,
                    level_updated=False,
                    kind="relic" if is_relic else "item",
                    item_id=item.id,
                    item_name=item.name,
                    level=prev_lvl or norm_level,
                    source=source,
                )

            was_new = prev_lvl is None
            level_updated = not was_new and norm_level is not None and norm_level > prev_lvl
            now_iso = datetime.now(UTC).isoformat()

            if is_relic:
                self._persist_relic_unlock_locked(item, norm_level, now_iso, source)
                self._known_relic_levels[item.id] = max(prev_lvl or 0, norm_level or 1)
                self._dirty_relics = True
            else:
                self._persist_item_unlock_locked(item, norm_level, hero_hint, now_iso, source)
                self._known_item_levels[item.id] = max(prev_lvl or 0, norm_level or 0)
                self._dirty_items = True

            if was_new and item.id not in self._pending_unlocks:
                self._pending_unlocks.append(item.id)

        if is_relic:
            self._invalidate_live_relic_caches()

        if recalculate:
            self.recalculate_if_needed()

        return UnlockRegistrationResult(
            changed=True,
            was_new=was_new,
            level_updated=level_updated,
            kind="relic" if is_relic else "item",
            item_id=item.id,
            item_name=item.name,
            level=norm_level if norm_level is not None else (1 if is_relic else None),
            source=source,
        )

    def _persist_relic_unlock_locked(
        self,
        item: ItemDef,
        level: int | None,
        now_iso: str,
        source: str,
    ) -> None:
        doc: dict[str, Any] = {}
        if self.relics_path.is_file():
            try:
                loaded = json.loads(self.relics_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    doc = loaded
            except (OSError, json.JSONDecodeError):
                doc = {}

        meta = dict(doc.get("metadata") or {})
        unlocked_list: list[dict[str, Any]] = [
            dict(r) for r in (doc.get("unlocked") or ()) if isinstance(r, dict)
        ]
        locked_list: list[dict[str, Any]] = [
            dict(r) for r in (doc.get("locked") or ()) if isinstance(r, dict)
        ]

        # Remove from locked list if transitioning from locked -> unlocked
        locked_list = [r for r in locked_list if str(r.get("id") or "").strip().lower() != item.id]

        existing = next(
            (r for r in unlocked_list if str(r.get("id") or "").strip().lower() == item.id),
            None,
        )
        if existing is not None:
            if level is not None and level > int(existing.get("level") or 0):
                existing["level"] = level
            existing["last_seen_at"] = now_iso
            existing["last_source"] = source
        else:
            unlocked_list.append(
                {
                    "id": item.id,
                    "name": item.name,
                    "level": level if level is not None else 1,
                    "shards": 0,
                    "shards_needed": 40,
                    "unlock_hero": item.unlock_hero or "shared",
                    "unlocked_at": now_iso,
                    "source": source,
                }
            )

        unlocked_ids = sorted(
            {
                *(str(r).strip().lower() for r in (doc.get("unlocked_ids") or ()) if str(r).strip()),
                *(str(r.get("id") or "").strip().lower() for r in unlocked_list if r.get("id")),
            }
        )
        locked_ids = sorted(
            str(r.get("id") or "").strip().lower()
            for r in locked_list
            if r.get("id") and str(r.get("id") or "").strip().lower() not in unlocked_ids
        )

        meta["relics_found"] = len(unlocked_ids)
        meta["relics_total"] = max(int(meta.get("relics_total") or 37), len(unlocked_ids) + len(locked_ids))
        meta["last_unlock_at"] = now_iso
        meta["last_unlock_source"] = source

        doc["metadata"] = meta
        doc["unlocked_ids"] = unlocked_ids
        doc["locked_ids"] = locked_ids
        doc["unlocked"] = sorted(unlocked_list, key=lambda r: (int(r.get("level") or 0), str(r.get("id") or "")))
        doc["locked"] = sorted(locked_list, key=lambda r: str(r.get("unlock_hero") or r.get("id") or ""))

        _write_json_atomic(self.relics_path, doc)
        self._relics_mtime_ns = self.relics_path.stat().st_mtime_ns

    def _persist_item_unlock_locked(
        self,
        item: ItemDef,
        level: int | None,
        hero_hint: str | None,
        now_iso: str,
        source: str,
    ) -> None:
        rows: list[dict[str, Any]] = []
        if self.items_path.is_file():
            try:
                loaded = json.loads(self.items_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    rows = [dict(r) for r in loaded if isinstance(r, dict)]
            except (OSError, json.JSONDecodeError):
                rows = []

        hero_label = (item.hero or hero_hint or "Shared").strip() or "Shared"
        existing = next(
            (
                r
                for r in rows
                if (str(r.get("id") or "").strip().lower() == item.id)
                or (slugify_name(str(r.get("name") or "")) == item.id)
            ),
            None,
        )
        if existing is not None:
            existing["id"] = item.id
            if level is not None and level > int(existing.get("level") or 0):
                existing["level"] = level
            existing["audited_at"] = now_iso
            existing["last_source"] = source
        else:
            rows.append(
                {
                    "id": item.id,
                    "name": item.name,
                    "hero": hero_label,
                    "rarity": item.rarity,
                    "cost": item.cost,
                    "level": level if level is not None else 1,
                    "shards": None,
                    "shards_needed": None,
                    "is_bag": item.is_bag,
                    "stats": {},
                    "effects": [],
                    "raw_ocr": [item.name],
                    "audited_at": now_iso,
                    "source": source,
                }
            )

        rows.sort(key=lambda r: (str(r.get("hero") or ""), str(r.get("name") or "")))
        _write_json_atomic(self.items_path, rows)
        self._items_mtime_ns = self.items_path.stat().st_mtime_ns

        # Keep item count metadata in unlocked_relics.json in sync when present.
        if self.relics_path.is_file():
            try:
                rdoc = json.loads(self.relics_path.read_text(encoding="utf-8"))
                if isinstance(rdoc, dict):
                    meta = dict(rdoc.get("metadata") or {})
                    meta["items_saved_to_unlocked_catalog"] = len(rows)
                    meta["last_item_unlock_at"] = now_iso
                    rdoc["metadata"] = meta
                    banner = rdoc.get("items_banner_by_hero")
                    if isinstance(banner, dict) and hero_label in banner and isinstance(banner[hero_label], dict):
                        hero_cnt = sum(1 for r in rows if str(r.get("hero") or "") == hero_label)
                        banner[hero_label]["captured_in_catalog"] = hero_cnt
                        banner[hero_label]["found"] = max(int(banner[hero_label].get("found") or 0), hero_cnt)
                    _write_json_atomic(self.relics_path, rdoc)
                    self._relics_mtime_ns = self.relics_path.stat().st_mtime_ns
            except (OSError, json.JSONDecodeError):
                pass

    def register_unlocks_from_ocr_texts(
        self,
        texts: Sequence[str],
        *,
        catalog: Catalog | None = None,
        source: str = "chest_reveal",
        require_unlock_signal: bool = True,
        recalculate: bool = False,
    ) -> list[UnlockRegistrationResult]:
        """Scan OCR lines (e.g., chest reveal or unlock modal) and register any exact catalog matches."""
        cleaned = [str(t).strip() for t in texts if str(t).strip()]
        if not cleaned:
            return []
        joined_low = " ".join(cleaned).lower()
        if require_unlock_signal and not any(tok in joined_low for tok in _UNLOCK_SIGNAL_WORDS):
            return []

        cat = self._get_catalog(catalog)
        level = extract_level_from_texts(cleaned)
        results: list[UnlockRegistrationResult] = []
        seen_ids: set[str] = set()

        for line in cleaned:
            if len(line) < 3 or line.isdigit():
                continue
            item = self._resolve_catalog_item(line, cat)
            if item is None or item.id in seen_ids:
                continue
            seen_ids.add(item.id)
            res = self.register_observed_item(
                item.id,
                catalog=cat,
                level=level,
                source=source,
                recalculate=False,
            )
            if res.changed:
                results.append(res)

        if recalculate and results:
            self.recalculate_if_needed()
        return results

    def recalculate_if_needed(self, *, force: bool = False) -> SynergyRecalculationReport | None:
        """Recompile `catalog_compiled.json` and recalculate Season 8 synergies if dirty (or forced)."""
        with self._lock:
            if not force and not (self._dirty_items or self._dirty_relics):
                return None
            pending = tuple(self._pending_unlocks)

        t0 = time.perf_counter()

        # Snapshot previous #1 owned-hero pairs to report any synergy shifts.
        prev_top: dict[str, tuple[str, str]] = {}
        if self.synergy_json_path.is_file():
            try:
                old_syn = json.loads(self.synergy_json_path.read_text(encoding="utf-8"))
                for h, pairs in (old_syn.get("owned_heroes_top_pairs") or {}).items():
                    if isinstance(pairs, list) and pairs and isinstance(pairs[0], dict):
                        prev_top[h] = (
                            str(pairs[0].get("relic_id") or ""),
                            str(pairs[0].get("unique_id") or ""),
                        )
            except (OSError, json.JSONDecodeError):
                pass

        # 1. Recompile catalog artifact atomically
        clear_compiled_catalog_cache()
        artifact = compile_catalog_artifact(repo_root=self.repo_root)

        # 2. Clear all synergy caches & rebuild SynergyGraph against freshly compiled catalog
        from backpack_brawl_bot.synergy_engine import (
            ALL_HEROES,
            OWNED_HEROES,
            SynergyGraph,
            build_hero_relic_unique_matrix,
            clear_relic_unique_cache,
            clear_synergy_graph_cache,
            format_synergy_matrix_md,
            get_synergy_graph,
            load_account_unlocked_relics,
        )

        clear_synergy_graph_cache()
        clear_relic_unique_cache()
        self._invalidate_live_relic_caches()

        compiled_cat = load_compiled_catalog(self.repo_root / "data" / "catalog_compiled.json")
        graph = (
            SynergyGraph(catalog=compiled_cat)
            if self.repo_root != _REPO_ROOT
            else get_synergy_graph()
        )
        acct_relics = load_account_unlocked_relics(self.relics_path)
        edge_types = Counter(
            attrs.get("edge_type") for _, _, _, attrs in graph.graph.edges(keys=True, data=True)
        )

        # 3. Compute account-filtered Hero x Relic x Round-8 Unique matrices
        use_custom_graph = graph if self.repo_root != _REPO_ROOT else None
        acct_matrix_by_hero = {
            h: build_hero_relic_unique_matrix(
                h,
                unlocked_relics=acct_relics,
                graph=use_custom_graph,
            )
            for h in ALL_HEROES
        }

        top_pair_changes: dict[str, tuple[str, str]] = {}
        for h in OWNED_HEROES:
            pairs = acct_matrix_by_hero.get(h) or []
            if not pairs:
                continue
            cur_pair = (pairs[0].relic_id, pairs[0].unique_id)
            if h in prev_top and prev_top[h] != cur_pair:
                top_pair_changes[h] = cur_pair

        unlocked_items_count = 0
        if self.items_path.is_file():
            try:
                raw_uc = json.loads(self.items_path.read_text(encoding="utf-8"))
                if isinstance(raw_uc, list):
                    unlocked_items_count = len(raw_uc)
            except (OSError, json.JSONDecodeError):
                pass

        locked_ids: list[str] = []
        banner_found: int | None = None
        banner_total: int | None = None
        if self.relics_path.is_file():
            try:
                rdoc = json.loads(self.relics_path.read_text(encoding="utf-8"))
                if isinstance(rdoc, dict):
                    locked_ids = list(rdoc.get("locked_ids") or ())
                    meta = rdoc.get("metadata") or {}
                    banner_found = meta.get("items_found_banner")
                    banner_total = meta.get("items_total_banner")
            except (OSError, json.JSONDecodeError):
                pass

        unlocked_relics_count = len(acct_relics) if acct_relics is not None else len(graph.relic_ids)
        gen_iso = datetime.now(UTC).isoformat()

        synergy_payload: dict[str, Any] = {
            "generated_at": gen_iso,
            "catalog_counts": artifact["counts"],
            "unlocked_items_count": unlocked_items_count,
            "unlocked_items_banner": {"found": banner_found, "total": banner_total},
            "graph_stats": {
                "nodes": graph.graph.number_of_nodes(),
                "edges": graph.graph.number_of_edges(),
                "edge_types": dict(edge_types),
                "craft_dag_nodes": graph.craft_dag.number_of_nodes(),
                "craft_dag_edges": graph.craft_dag.number_of_edges(),
            },
            "account_relic_pool": {
                "unlocked_count": unlocked_relics_count,
                "total_count": len(graph.relic_ids),
                "unlocked_ids": sorted(acct_relics) if acct_relics is not None else list(graph.relic_ids),
                "locked_ids": locked_ids,
            },
            "owned_heroes_top_pairs": {
                h: [p.model_dump() for p in acct_matrix_by_hero[h][:20]]
                for h in OWNED_HEROES
            },
            "all_heroes_top5_account_pool": {
                h: [p.model_dump() for p in acct_matrix_by_hero[h][:5]]
                for h in ALL_HEROES
            },
        }
        _write_json_atomic(self.synergy_json_path, synergy_payload)

        md_header = (
            f"# Season 8 Item & Relic Synergy Matrix — Account Pool ({unlocked_relics_count}/{len(graph.relic_ids)} Relics)\n\n"
            f"Generated: `{gen_iso}` | Catalog: `{artifact['counts']['items']}` items, "
            f"`{artifact['counts']['recipes']}` 2-ing + `{artifact['counts']['multi_recipes']}` multi recipes, "
            f"`{artifact['counts']['synergy_enriched_items']}` synergy-enriched | "
            f"Account: `{unlocked_relics_count}/{len(graph.relic_ids)}` Relics, "
            f"`{unlocked_items_count}` indexed unlocked items | "
            f"Graph: `{graph.graph.number_of_nodes()}` nodes, `{graph.graph.number_of_edges()}` edges.\n"
        )
        md_sections = [md_header]
        for h in OWNED_HEROES:
            md_sections.append(
                format_synergy_matrix_md(
                    h,
                    acct_matrix_by_hero[h],
                    top=10,
                    archetypes=graph.get_hero_archetypes(h),
                )
            )
        _write_text_atomic(self.synergy_md_path, "\n\n---\n\n".join(md_sections) + "\n")

        with self._lock:
            self._dirty_items = False
            self._dirty_relics = False
            self._pending_unlocks.clear()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SynergyRecalculationReport(
            catalog_items=int(artifact["counts"]["items"]),
            catalog_recipes=int(artifact["counts"]["recipes"]),
            catalog_multi_recipes=int(artifact["counts"]["multi_recipes"]),
            synergy_enriched_items=int(artifact["counts"]["synergy_enriched_items"]),
            graph_nodes=graph.graph.number_of_nodes(),
            graph_edges=graph.graph.number_of_edges(),
            unlocked_relics_count=unlocked_relics_count,
            unlocked_items_count=unlocked_items_count,
            registered_unlocks=pending,
            top_pair_changes=top_pair_changes,
            elapsed_ms=round(elapsed_ms, 1),
            json_path=str(self.synergy_json_path),
            md_path=str(self.synergy_md_path),
        )


_DEFAULT_REGISTRY: AccountCollectionRegistry | None = None
_DEFAULT_REGISTRY_LOCK = threading.Lock()


def get_collection_registry(repo_root: Path | None = None) -> AccountCollectionRegistry:
    """Return the shared default `AccountCollectionRegistry` (or a scoped one for `repo_root`)."""
    if repo_root is not None:
        return AccountCollectionRegistry(repo_root=repo_root)
    global _DEFAULT_REGISTRY
    with _DEFAULT_REGISTRY_LOCK:
        if _DEFAULT_REGISTRY is None:
            _DEFAULT_REGISTRY = AccountCollectionRegistry()
        return _DEFAULT_REGISTRY
