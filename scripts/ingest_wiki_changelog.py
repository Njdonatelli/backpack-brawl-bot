"""Ingest the 90-day Backpack Brawl Wiki changelog via MediaWiki API."""

from __future__ import annotations

import argparse
import json
import re
import urllib.parse
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from backpack_brawl_bot.models.catalog_builder import load_full_catalog, slugify_name

WIKI_API_URL = "https://backpackbrawl.wiki.gg/api.php"
SOURCE_URL = (
    "https://backpackbrawl.wiki.gg/wiki/Special:RecentChanges"
    "?hidebots=1&hidecategorization=1&limit=500&days=90&enhanced=1&urlversion=2"
)
USER_AGENT = "BackpackBrawlBot/1.0 (local research)"

_CELL_KEY_RE = re.compile(r"^r(\d+)c(\d+)$")
_RECIPE_OLD_RE = re.compile(r"^recipe(\d+)Result$")
_RECIPE_NEW_R_RE = re.compile(r"^Rr(\d+)$")
_RECIPE_NEW_C_RE = re.compile(r"^Cr(\d+)$")

_INT_FIELDS = ("cost", "damageMin", "damageMax", "accuracy", "critChance", "critDamage")
_FLOAT_FIELDS = ("cooldown", "staminaCost")


def _api_get(params: dict[str, str]) -> dict[str, Any]:
    """Perform a GET request against the Backpack Brawl MediaWiki API."""
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(
        f"{WIKI_API_URL}?{query}",
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_recent_changes(days: int = 90, limit: int = 500) -> list[dict[str, Any]]:
    """Fetch non-bot edit/new recent changes within the last `days` days."""
    rcend = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries: list[dict[str, Any]] = []
    rccontinue: str | None = None

    while len(entries) < limit:
        batch_limit = min(500, limit - len(entries))
        params: dict[str, str] = {
            "action": "query",
            "list": "recentchanges",
            "rcshow": "!bot",
            "rctype": "edit|new",
            "rclimit": str(batch_limit),
            "rcend": rcend,
            "rcprop": "title|ids|sizes|flags|user|timestamp|comment",
            "format": "json",
        }
        if rccontinue is not None:
            params["rccontinue"] = rccontinue
        payload = _api_get(params)
        batch = payload.get("query", {}).get("recentchanges") or []
        entries.extend(batch)
        cont = payload.get("continue") or {}
        rccontinue = cont.get("rccontinue")
        if not rccontinue or not batch:
            break

    return entries[:limit]


def fetch_page_wikitext(titles: list[str], batch_size: int = 50) -> dict[str, str]:
    """Batch-fetch main-slot wikitext for the given page titles."""
    out: dict[str, str] = {}
    unique_titles = list(dict.fromkeys(titles))
    for i in range(0, len(unique_titles), batch_size):
        chunk = unique_titles[i : i + batch_size]
        payload = _api_get(
            {
                "action": "query",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "titles": "|".join(chunk),
                "format": "json",
            }
        )
        pages = payload.get("query", {}).get("pages") or {}
        for page in pages.values():
            title = str(page.get("title") or "")
            revs = page.get("revisions") or []
            if not title or not revs:
                continue
            content = revs[0].get("slots", {}).get("main", {}).get("*")
            if isinstance(content, str):
                out[title] = content
    return out


def _extract_template_params(wikitext: str) -> tuple[str, dict[str, str]] | None:
    """Find `{{Item` or `{{NItem` and parse top-level `| key = value` pairs."""
    m = re.search(r"\{\{\s*(N?Item)\b", wikitext)
    if not m:
        return None
    template_name = m.group(1)
    start = m.start()
    depth = 0
    end = len(wikitext)
    idx = start
    while idx < len(wikitext) - 1:
        two = wikitext[idx : idx + 2]
        if two == "{{":
            depth += 1
            idx += 2
            continue
        if two == "}}":
            depth -= 1
            idx += 2
            if depth == 0:
                end = idx
                break
            continue
        idx += 1

    block = wikitext[m.end() : end - 2] if end > m.end() else wikitext[m.end() :]
    params: dict[str, str] = {}
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        body = line[1:]
        if "=" not in body:
            continue
        key, val = body.split("=", 1)
        k = key.strip()
        v = val.strip()
        if k and not k.startswith("{{"):
            params[k] = v
    return template_name, params


def _parse_int(val: str | None) -> int | None:
    if not val:
        return None
    try:
        return int(float(val.strip()))
    except ValueError:
        return None


def _parse_float(val: str | None) -> float | None:
    if not val:
        return None
    try:
        return round(float(val.strip()), 3)
    except ValueError:
        return None


def _normalize_grid(params: dict[str, str]) -> tuple[list[list[int]], list[list[int]]]:
    raw_cells: list[tuple[int, int]] = []
    raw_stars: list[tuple[int, int]] = []
    for k, v in params.items():
        m = _CELL_KEY_RE.match(k)
        if not m:
            continue
        r, c = int(m.group(1)), int(m.group(2))
        val = v.strip().lower()
        if val == "i":
            raw_cells.append((r, c))
        elif val == "s":
            raw_stars.append((r, c))

    if not raw_cells:
        return [], []
    min_r = min(r for r, _ in raw_cells)
    min_c = min(c for _, c in raw_cells)
    cells = sorted([r - min_r, c - min_c] for r, c in raw_cells)
    stars = sorted([r - min_r, c - min_c] for r, c in raw_stars)
    return cells, stars


def _extract_recipes(params: dict[str, str], page_title: str) -> list[dict[str, Any]]:
    recipes: list[dict[str, Any]] = []

    def _add(res_name: str, ing_names: list[str]) -> None:
        res_clean = res_name.strip()
        ings_clean = [x.strip() for x in ing_names if x.strip()]
        res_slug = slugify_name(res_clean)
        ing_slugs = [slugify_name(x) for x in ings_clean]
        if not res_slug or not ings_clean or any(not s for s in ing_slugs):
            return
        recipes.append(
            {
                "ingredients": ing_slugs,
                "ingredient_names": ings_clean,
                "result_id": res_slug,
                "result_name": res_clean,
                "source_page": page_title,
            }
        )

    for k, v in params.items():
        m_old = _RECIPE_OLD_RE.match(k)
        if m_old and v:
            n = m_old.group(1)
            ings = [params.get(f"recipe{n}Ingredient{i}", "") for i in range(1, 6)]
            _add(v, ings)
            continue
        m_rr = _RECIPE_NEW_R_RE.match(k)
        if m_rr and v:
            n = m_rr.group(1)
            ings = [params.get(f"Rr{n}i{i}", "") for i in range(1, 6)]
            _add(v, ings)
            continue
        m_cr = _RECIPE_NEW_C_RE.match(k)
        if m_cr and v:
            n = m_cr.group(1)
            ings = [params.get(f"Cr{n}i{i}", "") for i in range(1, 6)]
            _add(v, ings)

    return recipes


def parse_wiki_item_template(wikitext: str, page_title: str) -> dict[str, Any] | None:
    """Parse `{{Item}}` or `{{NItem}}` wikitext into structured item + recipe metadata."""
    extracted = _extract_template_params(wikitext, )
    if extracted is None:
        return None
    template_name, params = extracted
    name = (params.get("name") or page_title).strip()
    slug = slugify_name(name)
    if not slug:
        return None

    types = [params[k].strip() for k in ("type1", "type2") if params.get(k, "").strip()]
    cells, stars = _normalize_grid(params)
    purch_raw = params.get("purchasable", "").strip().lower()
    purchasable: bool | None = (
        True if purch_raw == "yes" else (False if purch_raw == "no" else None)
    )

    record: dict[str, Any] = {
        "name": name,
        "slug": slug,
        "template": template_name,
        "rarity": (params.get("rarity") or "").strip().lower(),
        "types": types,
        "cost": _parse_int(params.get("cost")),
        "hero": (params.get("hero") or "Shared").strip(),
        "unlock_source": (params.get("unlockSource") or "").strip(),
        "purchasable": purchasable,
        "cells": cells,
        "stars": stars,
        "recipes": _extract_recipes(params, page_title),
    }

    field_map = {
        "damageMin": "damage_min",
        "damageMax": "damage_max",
        "accuracy": "accuracy",
        "critChance": "crit_chance",
        "critDamage": "crit_damage",
    }
    for src_k, dst_k in field_map.items():
        val = _parse_int(params.get(src_k))
        if val is not None:
            record[dst_k] = val
    for src_k, dst_k in (("cooldown", "cooldown"), ("staminaCost", "stamina_cost")):
        val_f = _parse_float(params.get(src_k))
        if val_f is not None:
            record[dst_k] = val_f

    return record


def merge_into_enrichment(
    changelog_data: dict[str, Any], enrichment_path: Path
) -> dict[str, int]:
    """Merge valid item grids and deduplicated 2-ingredient recipes into enrichment JSON."""
    if enrichment_path.exists():
        enrichment = json.loads(enrichment_path.read_text(encoding="utf-8"))
    else:
        enrichment = {"source": "backpackbrawlpro.com/api/builder-items", "items": {}, "recipes": []}

    items: dict[str, dict[str, Any]] = dict(enrichment.get("items") or {})
    existing_recipes: list[dict[str, Any]] = list(enrichment.get("recipes") or [])

    items_added = 0
    items_updated = 0
    for slug, parsed in (changelog_data.get("items") or {}).items():
        cells = parsed.get("cells") or []
        if not cells:
            continue
        if slug not in items:
            entry: dict[str, Any] = {
                "name": parsed["name"],
                "cells": cells,
                "stars": parsed.get("stars") or [],
                "star_tags": [],
                "star_bonus": 2.0 if parsed.get("stars") else 0.0,
                "is_bag": any("bag" in t.lower() for t in (parsed.get("types") or [])),
            }
            if parsed.get("cost") is not None:
                entry["cost"] = int(parsed["cost"])
            if parsed.get("cooldown") is not None:
                entry["cooldown"] = float(parsed["cooldown"])
            if parsed.get("hero"):
                entry["hero"] = str(parsed["hero"]).title()
            if parsed.get("rarity"):
                entry["rarity"] = str(parsed["rarity"]).lower()
            items[slug] = entry
            items_added += 1
        elif parsed.get("cooldown") is not None and "cooldown" not in items[slug]:
            items[slug]["cooldown"] = float(parsed["cooldown"])
            items_updated += 1

    seen_recipes: set[tuple[str, tuple[str, str]]] = set()
    merged_recipes: list[dict[str, Any]] = []
    for rec in existing_recipes:
        ings = rec.get("ingredients") or []
        rid = str(rec.get("result_id") or "")
        if len(ings) == 2 and rid:
            key = (rid, tuple(sorted((str(ings[0]), str(ings[1])))))
            if key not in seen_recipes:
                seen_recipes.add(key)
                merged_recipes.append(rec)

    recipes_added = 0
    for rec in changelog_data.get("recipes") or []:
        ings = rec.get("ingredients") or []
        rid = str(rec.get("result_id") or "")
        if len(ings) != 2 or not rid or not ings[0] or not ings[1]:
            continue
        pair = tuple(sorted((str(ings[0]), str(ings[1]))))
        key = (rid, pair)  # type: ignore[assignment]
        if key not in seen_recipes:
            seen_recipes.add(key)
            merged_recipes.append(
                {
                    "ingredients": [str(ings[0]), str(ings[1])],
                    "result_id": rid,
                    "craft_bonus": 12.0,
                    "requires_adjacency": True,
                }
            )
            recipes_added += 1

    merged_recipes.sort(key=lambda r: (r["result_id"], r["ingredients"]))
    enrichment["items"] = dict(sorted(items.items()))
    enrichment["recipes"] = merged_recipes
    enrichment_path.parent.mkdir(parents=True, exist_ok=True)
    enrichment_path.write_text(
        json.dumps(enrichment, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "items_added": items_added,
        "items_updated": items_updated,
        "recipes_added": recipes_added,
        "total_enrichment_items": len(enrichment["items"]),
        "total_enrichment_recipes": len(merged_recipes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Backpack Brawl Wiki 90-day changelog.")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "wiki_changelog_90d.json",
    )
    parser.add_argument(
        "--enrichment",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "wiki_catalog_enrichment.json",
    )
    parser.add_argument("--no-merge-enrichment", action="store_true")
    args = parser.parse_args()

    rc_entries = fetch_recent_changes(days=args.days, limit=args.limit)
    mainspace_entries = [e for e in rc_entries if int(e.get("ns", -1)) == 0]
    unique_titles = sorted({str(e["title"]) for e in mainspace_entries})
    new_pages = sorted({str(e["title"]) for e in mainspace_entries if e.get("type") == "new"})

    wikitexts = fetch_page_wikitext(unique_titles)
    parsed_items: dict[str, dict[str, Any]] = {}
    all_recipes: list[dict[str, Any]] = []
    seen_rec_keys: set[tuple[str, tuple[str, ...]]] = set()
    by_hero: dict[str, int] = {}
    notable_non_item_edits: list[dict[str, str]] = []

    for title in unique_titles:
        txt = wikitexts.get(title, "")
        parsed = parse_wiki_item_template(txt, title) if txt else None
        if parsed is not None:
            parsed_items[parsed["slug"]] = parsed
            hero = str(parsed.get("hero") or "Shared")
            by_hero[hero] = by_hero.get(hero, 0) + 1
            for rec in parsed.get("recipes") or []:
                r_key = (rec["result_id"], tuple(sorted(rec["ingredients"])))
                if r_key not in seen_rec_keys:
                    seen_rec_keys.add(r_key)
                    all_recipes.append(rec)
        else:
            comments = [
                str(e.get("comment") or "").strip()
                for e in mainspace_entries
                if e.get("title") == title and str(e.get("comment") or "").strip()
            ]
            notable_non_item_edits.append(
                {
                    "title": title,
                    "comment": " ; ".join(comments[:2])[:200],
                }
            )

    all_recipes.sort(key=lambda r: (r["result_id"], r["ingredients"]))
    changelog_data: dict[str, Any] = {
        "source_url": SOURCE_URL,
        "fetched_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_days": args.days,
        "summary": {
            "total_rc_entries": len(rc_entries),
            "mainspace_rc_entries": len(mainspace_entries),
            "unique_mainspace_pages": len(unique_titles),
            "new_mainspace_pages": len(new_pages),
            "parsed_items": len(parsed_items),
            "parsed_recipes": len(all_recipes),
            "by_hero": dict(sorted(by_hero.items())),
            "notable_non_item_edits": notable_non_item_edits,
        },
        "recent_changes": rc_entries,
        "pages": unique_titles,
        "items": dict(sorted(parsed_items.items())),
        "recipes": all_recipes,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(changelog_data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    merge_stats: dict[str, int] = {}
    if not args.no_merge_enrichment:
        merge_stats = merge_into_enrichment(changelog_data, args.enrichment)

    catalog = load_full_catalog()
    print(
        f"Ingested {len(rc_entries)} RC entries ({len(unique_titles)} mainspace pages, "
        f"{len(new_pages)} new) -> {len(parsed_items)} items, {len(all_recipes)} recipes. "
        f"Merge={merge_stats}. Catalog now has {len(catalog.items)} items and {len(catalog.recipes)} recipes."
    )


if __name__ == "__main__":
    main()
