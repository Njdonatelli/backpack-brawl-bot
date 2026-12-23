"""Build-time catalog compiler and fast compiled-artifact loader.

Compiles the overlapping catalog JSON sources (`official_encyclopedia.json`,
`wikigg_items.json`, `wikigg_recipes.json`, `wiki_catalog_enrichment.json`,
`ingame_catalog_shapes.json`, `unlocked_catalog.json`, and `wiki_buffs_debuffs.json`)
together with pre-parsed ability & synergy metadata into a single deterministic,
validated artifact at `data/catalog_compiled.json`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import pydantic_core

from backpack_brawl_bot import __version__
from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import Coord, ItemDef, RecipeDef, StarOffset

COMPILED_SCHEMA_VERSION: int = 2
_REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_COMPILED_CATALOG_PATH: Path = _REPO_ROOT / "data" / "catalog_compiled.json"

CATALOG_SOURCE_FILES: tuple[str, ...] = (
    "data/ingame_catalog_shapes.json",
    "data/official_encyclopedia.json",
    "data/unlocked_catalog.json",
    "data/wiki_buffs_debuffs.json",
    "data/wiki_catalog_enrichment.json",
    "data/wikigg_items.json",
    "data/wikigg_recipes.json",
)

_ITEM_DEFAULTS: dict[str, Any] = {
    name: field.default
    for name, field in ItemDef.model_fields.items()
    if not field.is_required()
}
_ITEM_FIELDS_SET: set[str] = set(ItemDef.model_fields.keys())
_RECIPE_FIELDS_SET: set[str] = set(RecipeDef.model_fields.keys())
_COORD_CACHE: dict[tuple[int, int], Coord] = {
    (r, c): Coord(row=r, col=c) for r in range(-4, 9) for c in range(-4, 9)
}
_STAR_CACHE: dict[tuple[int, int, tuple[str, ...], float], StarOffset] = {}


@dataclass(frozen=True)
class _CachedCompiledCatalog:
    compiled_mtime_ns: int
    compiled_size: int
    base_root: Path
    source_mtimes: dict[str, float | None]
    catalog: Catalog


_COMPILED_CACHE: dict[Path, _CachedCompiledCatalog] = {}


def clear_compiled_catalog_cache() -> None:
    """Clear the in-process compiled catalog cache (primarily for tests)."""
    _COMPILED_CACHE.clear()


def _collect_source_mtimes(repo_root: Path) -> dict[str, float | None]:
    """Capture rounded mtimes for all catalog source files under `repo_root`."""
    mtimes: dict[str, float | None] = {}
    for rel_path in sorted(CATALOG_SOURCE_FILES):
        src = repo_root / rel_path
        mtimes[rel_path] = round(src.stat().st_mtime, 6) if src.is_file() else None
    return mtimes


def _sources_are_fresh(source_mtimes: dict[str, Any], base_root: Path) -> bool:
    """Return True iff every tracked source file matches or predates `source_mtimes`."""
    if not isinstance(source_mtimes, dict) or not source_mtimes:
        return False
    for rel_path, recorded_mtime in source_mtimes.items():
        if not isinstance(rel_path, str):
            return False
        src = base_root / rel_path
        try:
            st = src.stat()
        except OSError:
            if recorded_mtime is not None:
                return False
            continue
        if recorded_mtime is None:
            return False
        if not isinstance(recorded_mtime, (int, float)):
            return False
        if round(st.st_mtime, 6) > float(recorded_mtime) + 1e-6:
            return False
    return True


def _resolve_source_base_root(
    compiled_path: Path,
    explicit_path: Path | None,
    source_mtimes: dict[str, Any],
) -> Path:
    """Resolve the repository root against which `source_mtimes` paths are evaluated."""
    if explicit_path is None:
        return _REPO_ROOT
    candidate_root = compiled_path.parent.parent if compiled_path.parent.name == "data" else None
    if candidate_root is not None and any(
        (candidate_root / rel).exists()
        for rel in source_mtimes
        if isinstance(rel, str)
    ):
        return candidate_root
    return _REPO_ROOT


def _is_4_connected_coords(cells: Sequence[Coord]) -> bool:
    """Return True iff `cells` is non-empty and forms a single 4-connected component."""
    pts = {(c.row, c.col) for c in cells}
    if not pts:
        return False
    start = next(iter(pts))
    visited = {start}
    stack = [start]
    while stack:
        r, c = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (r + dr, c + dc)
            if nb in pts and nb not in visited:
                visited.add(nb)
                stack.append(nb)
    return len(visited) == len(pts)


def _validate_compiled_catalog(catalog: Catalog, repo_root: Path) -> None:
    """Validate Season 8 catalog invariants against `official_encyclopedia.json`."""
    data_dir = repo_root / "data"
    official_path = data_dir / "official_encyclopedia.json"
    wiki_items_path = data_dir / "wikigg_items.json"
    ingame_shapes_path = data_dir / "ingame_catalog_shapes.json"

    official_payload: dict[str, Any] = (
        json.loads(official_path.read_text(encoding="utf-8"))
        if official_path.is_file()
        else {}
    )
    official_items: dict[str, Any] = (
        official_payload.get("items", {})
        if isinstance(official_payload, dict)
        else {}
    )
    wiki_items: dict[str, Any] = (
        json.loads(wiki_items_path.read_text(encoding="utf-8")).get("items", {})
        if wiki_items_path.is_file()
        else {}
    )
    ingame_items: dict[str, Any] = (
        json.loads(ingame_shapes_path.read_text(encoding="utf-8")).get("items", {})
        if ingame_shapes_path.is_file()
        else {}
    )

    if "twilight_scarb" in catalog.items:
        raise ValueError(
            "Compiled catalog validation failed: typo duplicate 'twilight_scarb' must be stripped"
        )

    empty_cell_items: list[str] = []
    disconnected_cell_items: list[str] = []
    clobbered_shapes: list[str] = []
    starting_and_round8_overlap: list[str] = []
    non_shared_relics: list[str] = []

    use_official_shapes = bool(official_items)
    for item_id, item in sorted(catalog.items.items()):
        if not item.cells:
            empty_cell_items.append(item_id)
        elif not _is_4_connected_coords(item.cells):
            disconnected_cell_items.append(item_id)

        if item.is_starting_hero_bag and item.is_round8_unique:
            starting_and_round8_overlap.append(item_id)
        if item.rarity.strip().lower() == "relic" and item.hero.strip().lower() != "shared":
            non_shared_relics.append(f"{item_id}({item.hero})")

        ig = ingame_items.get(item_id) if isinstance(ingame_items, dict) else None
        if isinstance(ig, dict) and ig.get("cells"):
            continue
        if use_official_shapes:
            off = official_items.get(item_id) if isinstance(official_items, dict) else None
            if isinstance(off, dict) and off.get("cells"):
                expected_cells = {(int(r), int(c)) for r, c in off["cells"]}
                cat_cells = {(c.row, c.col) for c in item.cells}
                if expected_cells != cat_cells:
                    clobbered_shapes.append(item_id)
        else:
            w = wiki_items.get(item_id) if isinstance(wiki_items, dict) else None
            if isinstance(w, dict) and w.get("cells"):
                wiki_cells = {(int(r), int(c)) for r, c in w["cells"]}
                cat_cells = {(c.row, c.col) for c in item.cells}
                if wiki_cells != cat_cells:
                    clobbered_shapes.append(item_id)

    if empty_cell_items:
        raise ValueError(
            f"Compiled catalog validation failed: {len(empty_cell_items)} items have empty cells: "
            f"{empty_cell_items[:10]}"
        )
    if disconnected_cell_items:
        raise ValueError(
            f"Compiled catalog validation failed: {len(disconnected_cell_items)} items have "
            f"non-4-connected cell footprints: {disconnected_cell_items[:10]}"
        )
    if clobbered_shapes:
        source_label = "official encyclopedia" if use_official_shapes else "verified wiki"
        raise ValueError(
            f"Compiled catalog validation failed: {len(clobbered_shapes)} {source_label} shapes "
            f"clobbered: {clobbered_shapes[:10]}"
        )
    if starting_and_round8_overlap:
        raise ValueError(
            f"Compiled catalog validation failed: {len(starting_and_round8_overlap)} Starting Hero "
            f"Bags tagged as is_round8_unique: {starting_and_round8_overlap[:10]}"
        )
    if non_shared_relics:
        raise ValueError(
            f"Compiled catalog validation failed: {len(non_shared_relics)} Relics do not have "
            f"hero='Shared': {non_shared_relics[:10]}"
        )

    invalid_recipes: list[str] = []
    self_loop_recipes: list[str] = []
    illegal_rarity_recipes: list[str] = []
    craft_dag: nx.DiGraph = nx.DiGraph()

    for rec_id, rec in sorted(catalog.recipes.items()):
        if rec.id != rec_id:
            invalid_recipes.append(f"{rec_id}: mismatched id '{rec.id}'")
            continue
        if len(rec.ingredients) != 2:
            invalid_recipes.append(f"{rec_id}: expected 2 ingredients, got {len(rec.ingredients)}")
            continue
        if rec.ingredients[0] not in catalog.items or rec.ingredients[1] not in catalog.items:
            invalid_recipes.append(f"{rec_id}: unknown ingredient in {rec.ingredients}")
            continue
        if rec.result_id not in catalog.items:
            invalid_recipes.append(f"{rec_id}: unknown result_id '{rec.result_id}'")
            continue
        if rec.result_id in rec.ingredients:
            self_loop_recipes.append(f"{rec_id}: {rec.ingredients} -> {rec.result_id}")
        res_rarity = catalog.items[rec.result_id].rarity.strip().lower()
        if res_rarity in ("relic", "unique"):
            illegal_rarity_recipes.append(f"{rec_id} ({res_rarity})")
        for ing in rec.ingredients:
            craft_dag.add_edge(ing, rec.result_id)

    for ings, result_id in catalog.multi_recipes:
        if len(ings) < 3:
            invalid_recipes.append(f"multi:{result_id}: expected >=3 ingredients, got {len(ings)}")
            continue
        if any(ing not in catalog.items for ing in ings):
            invalid_recipes.append(f"multi:{result_id}: unknown ingredient in {ings}")
            continue
        if result_id not in catalog.items:
            invalid_recipes.append(f"multi:{result_id}: unknown result_id '{result_id}'")
            continue
        if result_id in ings:
            self_loop_recipes.append(f"multi:{result_id}: {ings} -> {result_id}")
        res_rarity = catalog.items[result_id].rarity.strip().lower()
        if res_rarity in ("relic", "unique"):
            illegal_rarity_recipes.append(f"multi:{result_id} ({res_rarity})")
        for ing in ings:
            craft_dag.add_edge(ing, result_id)

    if invalid_recipes:
        raise ValueError(
            f"Compiled catalog validation failed: {len(invalid_recipes)} invalid recipe refs: "
            f"{invalid_recipes[:10]}"
        )
    if self_loop_recipes:
        raise ValueError(
            f"Compiled catalog validation failed: {len(self_loop_recipes)} self-loop recipes: "
            f"{self_loop_recipes[:10]}"
        )
    if illegal_rarity_recipes:
        raise ValueError(
            f"Compiled catalog validation failed: {len(illegal_rarity_recipes)} recipes produce "
            f"Relic/Unique items: {illegal_rarity_recipes[:10]}"
        )
    if not nx.is_directed_acyclic_graph(craft_dag):
        cycle = nx.find_cycle(craft_dag)
        raise ValueError(
            f"Compiled catalog validation failed: crafting DAG contains cycle: {cycle}"
        )

    if official_items:
        expected_relics = {
            iid
            for iid, rec in official_items.items()
            if isinstance(rec, dict)
            and rec.get("cells")
            and str(rec.get("rarity") or "").strip().lower() == "relic"
        }
        expected_uniques = {
            iid
            for iid, rec in official_items.items()
            if isinstance(rec, dict)
            and rec.get("cells")
            and str(rec.get("rarity") or "").strip().lower() == "unique"
        }
        expected_starting_bags: set[str] = set()
        heroes_block = official_payload.get("heroes")
        if isinstance(heroes_block, dict):
            for hd in heroes_block.values():
                if not isinstance(hd, dict):
                    continue
                for raw_id in hd.get("starting_backpack") or ():
                    iid = str(raw_id).strip()
                    if iid in expected_uniques:
                        expected_starting_bags.add(iid)
        expected_round8_uniques = expected_uniques - expected_starting_bags

        actual_relics = {
            iid for iid, it in catalog.items.items() if it.rarity.strip().lower() == "relic"
        }
        actual_starting_bags = {
            iid for iid, it in catalog.items.items() if it.is_starting_hero_bag
        }
        actual_round8_uniques = {
            iid for iid, it in catalog.items.items() if it.is_round8_unique
        }

        if actual_relics != expected_relics:
            raise ValueError(
                f"Compiled catalog validation failed: Relic count mismatch "
                f"(actual={len(actual_relics)}, expected={len(expected_relics)}, "
                f"diff={sorted(actual_relics ^ expected_relics)[:10]})"
            )
        if actual_starting_bags != expected_starting_bags:
            raise ValueError(
                f"Compiled catalog validation failed: Starting Hero Bag mismatch "
                f"(actual={len(actual_starting_bags)}, expected={len(expected_starting_bags)}, "
                f"diff={sorted(actual_starting_bags ^ expected_starting_bags)[:10]})"
            )
        if actual_round8_uniques != expected_round8_uniques:
            raise ValueError(
                f"Compiled catalog validation failed: Round-8 Unique mismatch "
                f"(actual={len(actual_round8_uniques)}, expected={len(expected_round8_uniques)}, "
                f"diff={sorted(actual_round8_uniques ^ expected_round8_uniques)[:10]})"
            )


def _hydrate_catalog_from_payload(data: dict[str, Any]) -> Catalog:
    """Hydrate a frozen `Catalog` from parsed compiled JSON with minimal overhead."""
    raw_items = data["items"]
    raw_recipes = data["recipes"]
    raw_multi = data["multi_recipes"]

    _new = object.__new__
    _sa = object.__setattr__
    _coord_cache = _COORD_CACHE
    _star_cache = _STAR_CACHE
    _defaults_copy = _ITEM_DEFAULTS.copy
    _item_cls = ItemDef
    _recipe_cls = RecipeDef
    _item_fields = _ITEM_FIELDS_SET
    _recipe_fields = _RECIPE_FIELDS_SET
    _coord_cls = Coord
    _star_cls = StarOffset

    items: dict[str, ItemDef] = {}
    for item_id, entry in raw_items.items():
        fields = _defaults_copy()
        fields.update(entry)
        fields["tags"] = tuple(fields["tags"])
        if "bag_bonus_tags" in entry:
            fields["bag_bonus_tags"] = tuple(entry["bag_bonus_tags"])
        if "subtypes" in entry:
            fields["subtypes"] = tuple(entry["subtypes"])
        if "star_target_tags" in entry:
            fields["star_target_tags"] = tuple(entry["star_target_tags"])
        if "mechanics_produced" in entry:
            fields["mechanics_produced"] = tuple(entry["mechanics_produced"])
        if "mechanics_consumed" in entry:
            fields["mechanics_consumed"] = tuple(entry["mechanics_consumed"])

        try:
            fields["cells"] = tuple(_coord_cache[(r, c)] for r, c in entry["cells"])
        except KeyError:
            fields["cells"] = tuple(
                _coord_cache.setdefault((r, c), _coord_cls(row=r, col=c))
                for r, c in entry["cells"]
            )

        if "stars" in entry:
            star_objs: list[StarOffset] = []
            for r, c, tf_list, bonus in entry["stars"]:
                tf = tuple(tf_list)
                sk = (r, c, tf, float(bonus))
                so = _star_cache.get(sk)
                if so is None:
                    so = _star_cls(row=r, col=c, tag_filter=tf, bonus=sk[3])
                    _star_cache[sk] = so
                star_objs.append(so)
            fields["stars"] = tuple(star_objs)

        item_obj = _new(_item_cls)
        _sa(item_obj, "__dict__", fields)
        _sa(item_obj, "__pydantic_fields_set__", _item_fields)
        _sa(item_obj, "__pydantic_extra__", None)
        _sa(item_obj, "__pydantic_private__", None)
        items[item_id] = item_obj

    recipes: dict[str, RecipeDef] = {}
    for rec_id, entry in raw_recipes.items():
        ings = entry["ingredients"]
        rec_obj = _new(_recipe_cls)
        _sa(
            rec_obj,
            "__dict__",
            {
                "id": entry["id"],
                "ingredients": (ings[0], ings[1]),
                "result_id": entry["result_id"],
                "craft_bonus": float(entry.get("craft_bonus", 12.0)),
                "requires_adjacency": bool(entry.get("requires_adjacency", True)),
            },
        )
        _sa(rec_obj, "__pydantic_fields_set__", _recipe_fields)
        _sa(rec_obj, "__pydantic_extra__", None)
        _sa(rec_obj, "__pydantic_private__", None)
        recipes[rec_id] = rec_obj

    multi_recipes = tuple((tuple(ings), str(res)) for ings, res in raw_multi)
    return Catalog(
        items=items,
        recipes=recipes,
        starter_seed=bool(data.get("starter_seed", False)),
        multi_recipes=multi_recipes,
    )


def compile_catalog_artifact(
    output_path: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Compile all catalog sources + ability/synergy metadata into a deterministic JSON artifact.

    Validates Season 8 catalog invariants before writing.
    """
    from backpack_brawl_bot.models.catalog_builder import load_full_catalog

    resolved_root = Path(repo_root).resolve() if repo_root is not None else _REPO_ROOT
    resolved_output = (
        Path(output_path)
        if output_path is not None
        else (resolved_root / "data" / "catalog_compiled.json")
    )

    if repo_root is None:
        catalog = load_full_catalog(use_compiled=False)
    else:
        data_dir = resolved_root / "data"
        catalog = load_full_catalog(
            unlocked_path=data_dir / "unlocked_catalog.json",
            enrichment_path=data_dir / "wiki_catalog_enrichment.json",
            wikigg_items_path=data_dir / "wikigg_items.json",
            wikigg_recipes_path=data_dir / "wikigg_recipes.json",
            ingame_shapes_path=data_dir / "ingame_catalog_shapes.json",
            official_encyclopedia_path=data_dir / "official_encyclopedia.json",
            use_compiled=False,
        )

    _validate_compiled_catalog(catalog, resolved_root)

    compiled_items: dict[str, dict[str, Any]] = {}
    synergy_enriched_count = 0

    for item_id in sorted(catalog.items):
        item_def = catalog.items[item_id]
        entry = item_def.model_dump(exclude={"cells", "stars"}, exclude_defaults=True)
        entry["cells"] = [[c.row, c.col] for c in item_def.cells]
        if item_def.stars:
            entry["stars"] = [
                [s.row, s.col, list(s.tag_filter), s.bonus] for s in item_def.stars
            ]

        star_targets = sorted(item_def.star_target_tags)
        produced = sorted(item_def.mechanics_produced)
        consumed = sorted(item_def.mechanics_consumed)
        if star_targets or produced or consumed:
            synergy_enriched_count += 1

        entry["star_target_tags"] = star_targets
        entry["mechanics_produced"] = produced
        entry["mechanics_consumed"] = consumed
        compiled_items[item_id] = entry

    compiled_recipes: dict[str, dict[str, Any]] = {
        rec_id: catalog.recipes[rec_id].model_dump(exclude_defaults=True)
        for rec_id in sorted(catalog.recipes)
    }
    compiled_multi: list[list[Any]] = [
        [list(ings), result_id] for ings, result_id in catalog.multi_recipes
    ]

    artifact: dict[str, Any] = {
        "schema_version": COMPILED_SCHEMA_VERSION,
        "bot_version": __version__,
        "starter_seed": catalog.starter_seed,
        "source_mtimes": _collect_source_mtimes(resolved_root),
        "counts": {
            "items": len(compiled_items),
            "recipes": len(compiled_recipes),
            "multi_recipes": len(compiled_multi),
            "synergy_enriched_items": synergy_enriched_count,
        },
        "items": compiled_items,
        "recipes": compiled_recipes,
        "multi_recipes": compiled_multi,
    }

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    serialized = (
        json.dumps(artifact, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
        + "\n"
    )
    tmp_output = resolved_output.with_suffix(resolved_output.suffix + ".tmp")
    tmp_output.write_text(serialized, encoding="utf-8")
    tmp_output.replace(resolved_output)
    _COMPILED_CACHE.pop(resolved_output.resolve(), None)
    return artifact


def load_compiled_catalog(
    compiled_path: Path | None = None,
    *,
    allow_stale: bool = False,
) -> Catalog | None:
    """Fast-load a `Catalog` from `data/catalog_compiled.json`, or return `None` if missing/stale."""
    path = Path(compiled_path) if compiled_path is not None else DEFAULT_COMPILED_CATALOG_PATH
    try:
        st = path.stat()
    except OSError:
        return None

    cache_key = path.resolve()
    cached = _COMPILED_CACHE.get(cache_key)
    if (
        cached is not None
        and cached.compiled_mtime_ns == st.st_mtime_ns
        and cached.compiled_size == st.st_size
    ):
        if allow_stale or _sources_are_fresh(cached.source_mtimes, cached.base_root):
            cat = cached.catalog
            return Catalog(
                items=dict(cat.items),
                recipes=dict(cat.recipes),
                starter_seed=cat.starter_seed,
                multi_recipes=cat.multi_recipes,
            )
        return None

    try:
        raw_bytes = path.read_bytes()
        data = pydantic_core.from_json(raw_bytes)
    except (OSError, ValueError):
        return None

    if not isinstance(data, dict):
        return None
    if data.get("schema_version") != COMPILED_SCHEMA_VERSION:
        return None
    source_mtimes = data.get("source_mtimes")
    if not isinstance(source_mtimes, dict):
        return None
    if (
        not isinstance(data.get("items"), dict)
        or not isinstance(data.get("recipes"), dict)
        or not isinstance(data.get("multi_recipes"), list)
    ):
        return None

    base_root = _resolve_source_base_root(path, compiled_path, source_mtimes)
    if not allow_stale and not _sources_are_fresh(source_mtimes, base_root):
        return None

    try:
        catalog = _hydrate_catalog_from_payload(data)
    except (KeyError, TypeError, ValueError):
        return None

    _COMPILED_CACHE[cache_key] = _CachedCompiledCatalog(
        compiled_mtime_ns=st.st_mtime_ns,
        compiled_size=st.st_size,
        base_root=base_root,
        source_mtimes=source_mtimes,
        catalog=catalog,
    )
    return Catalog(
        items=dict(catalog.items),
        recipes=dict(catalog.recipes),
        starter_seed=catalog.starter_seed,
        multi_recipes=catalog.multi_recipes,
    )
