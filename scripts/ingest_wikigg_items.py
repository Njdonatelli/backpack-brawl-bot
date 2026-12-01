"""Ingest all Backpack Brawl items and crafting recipes from backpackbrawl.wiki.gg."""

from __future__ import annotations

import argparse
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backpack_brawl_bot.models.catalog_builder import slugify_name

WIKI_API_URL = "https://backpackbrawl.wiki.gg/api.php"
FIRECRAWL_URL = "http://localhost:3002/v1/scrape"
USER_AGENT = "Mozilla/5.0 (compatible; backpack-brawl-bot/1.0)"

CARGO_ITEM_FIELDS = (
    "_pageName,name,rarity,type1,type2,type3,type4,cost,hero,unlockSource,"
    "purchasable,damageMin,damageMax,cooldown,accuracy,staminaCost,critChance,critDamage"
)
CARGO_PAGE_SIZE = 500
WIKITEXT_BATCH_SIZE = 50

_GRID_KEY_RE = re.compile(r"^r(\d+)c(\d+)$", re.IGNORECASE)
_ICON_TEMPLATE_RE = re.compile(r"\{\{\s*Icon\s*\|[^|}]+\|([^|}]+)(?:\|[^}]*)?\}\}", re.IGNORECASE)
_WIKILINK_RE = re.compile(r"\[\[(?:[^|\]]+\|)?([^\]]+)\]\]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _fetch_json_via_firecrawl(url: str, timeout: int = 45) -> dict[str, Any]:
    """Fetch JSON API URL via local Firecrawl fallback when direct HTTP fails."""
    payload = json.dumps(
        {"url": url, "formats": ["rawHtml"], "onlyMainContent": False}
    ).encode("utf-8")
    req = urllib.request.Request(
        FIRECRAWL_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw_html = str(body.get("data", {}).get("rawHtml") or "")
    text = html.unescape(_HTML_TAG_RE.sub("", raw_html)).strip()
    return json.loads(text)


def fetch_api_json(params: dict[str, Any], *, retries: int = 2) -> dict[str, Any]:
    """Query MediaWiki API directly, falling back to local Firecrawl on failure."""
    query = urllib.parse.urlencode(params)
    url = f"{WIKI_API_URL}?{query}"
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = exc
            try:
                return _fetch_json_via_firecrawl(url)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as fc_exc:
                last_err = fc_exc
        if attempt < retries:
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch wiki.gg API URL {url}: {last_err}")


def fetch_all_cargo_items() -> list[dict[str, Any]]:
    """Paginate the Cargo Item table until all rows are retrieved."""
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        data = fetch_api_json(
            {
                "action": "cargoquery",
                "tables": "Item",
                "fields": CARGO_ITEM_FIELDS,
                "limit": CARGO_PAGE_SIZE,
                "offset": offset,
                "format": "json",
            }
        )
        batch = [entry.get("title", {}) for entry in data.get("cargoquery", [])]
        rows.extend(batch)
        if len(batch) < CARGO_PAGE_SIZE:
            break
        offset += CARGO_PAGE_SIZE
        time.sleep(0.15)
    return rows


def fetch_wikitext_batches(page_titles: list[str]) -> dict[str, dict[str, str]]:
    """Batch-fetch raw wikitext and revision timestamps in groups of 50 titles."""
    result: dict[str, dict[str, str]] = {}
    unique_titles = list(dict.fromkeys(t for t in page_titles if t))
    for i in range(0, len(unique_titles), WIKITEXT_BATCH_SIZE):
        batch = unique_titles[i : i + WIKITEXT_BATCH_SIZE]
        data = fetch_api_json(
            {
                "action": "query",
                "titles": "|".join(batch),
                "prop": "revisions",
                "rvprop": "content|timestamp",
                "rvslots": "main",
                "redirects": 1,
                "format": "json",
            }
        )
        query = data.get("query", {})
        norm_map = {m["from"]: m["to"] for m in query.get("normalized", [])}
        redir_map = {m["from"]: m["to"] for m in query.get("redirects", [])}

        pages_by_title: dict[str, dict[str, str]] = {}
        for page in query.get("pages", {}).values():
            title = str(page.get("title") or "")
            revs = page.get("revisions") or []
            if not revs:
                continue
            rev = revs[0]
            content = str(rev.get("slots", {}).get("main", {}).get("*") or "")
            timestamp = str(rev.get("timestamp") or "")
            pages_by_title[title] = {"wikitext": content, "timestamp": timestamp}

        for orig_title in batch:
            resolved = norm_map.get(orig_title, orig_title)
            resolved = redir_map.get(resolved, resolved)
            if resolved in pages_by_title:
                result[orig_title] = pages_by_title[resolved]

        if i + WIKITEXT_BATCH_SIZE < len(unique_titles):
            time.sleep(0.15)
    return result


def extract_template_params(
    wikitext: str,
    template_names: tuple[str, ...] = ("item", "nitem"),
) -> tuple[str, dict[str, str]]:
    """Parse the first matching MediaWiki template into (template_name, {param: value})."""
    pattern = re.compile(
        r"\{\{\s*(" + "|".join(re.escape(n) for n in template_names) + r")\b",
        re.IGNORECASE,
    )
    match = pattern.search(wikitext)
    if not match:
        return "", {}

    tpl_name = match.group(1)
    start = match.end()
    depth = 1
    idx = start
    end = len(wikitext)
    while idx < len(wikitext) - 1:
        two = wikitext[idx : idx + 2]
        if two == "{{":
            depth += 1
            idx += 2
            continue
        if two == "}}":
            depth -= 1
            if depth == 0:
                end = idx
                break
            idx += 2
            continue
        idx += 1

    body = wikitext[start:end]
    # Split body on top-level '|' (outside nested {{...}} and [[...]])
    parts: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    bracket_depth = 0
    i = 0
    while i < len(body):
        two = body[i : i + 2]
        if two == "{{":
            brace_depth += 1
            buf.append(two)
            i += 2
            continue
        if two == "}}" and brace_depth > 0:
            brace_depth -= 1
            buf.append(two)
            i += 2
            continue
        if two == "[[":
            bracket_depth += 1
            buf.append(two)
            i += 2
            continue
        if two == "]]" and bracket_depth > 0:
            bracket_depth -= 1
            buf.append(two)
            i += 2
            continue
        if body[i] == "|" and brace_depth == 0 and bracket_depth == 0:
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(body[i])
        i += 1
    if buf:
        parts.append("".join(buf))

    params: dict[str, str] = {}
    for part in parts:
        if "=" not in part:
            continue
        key, val = part.split("=", 1)
        clean_key = key.strip()
        if clean_key:
            params[clean_key] = val.strip()
    return tpl_name, params


def clean_wiki_text(text: str) -> str:
    """Convert wiki icon templates and markup into readable plain text."""
    if not text:
        return ""
    cleaned = _ICON_TEMPLATE_RE.sub(r" \1 ", text)
    cleaned = _WIKILINK_RE.sub(r"\1", cleaned)
    cleaned = cleaned.replace("'''", "").replace("''", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.:;%)])", r"\1", cleaned)
    cleaned = re.sub(r"\(\s+", "(", cleaned)
    return cleaned


def parse_grid_from_params(params: dict[str, str]) -> tuple[list[list[int]], list[list[int]]]:
    """Extract normalized (cells, stars) from r1c1..r8c8 template parameters."""
    raw_cells: list[tuple[int, int]] = []
    raw_stars: list[tuple[int, int]] = []
    for key, val in params.items():
        m = _GRID_KEY_RE.match(key)
        if not m:
            continue
        r = int(m.group(1))
        c = int(m.group(2))
        code = val.strip().lower()
        if code == "i":
            raw_cells.append((r, c))
        elif code == "s":
            raw_stars.append((r, c))

    if not raw_cells:
        return [], []

    min_r = min(r for r, _ in raw_cells)
    min_c = min(c for _, c in raw_cells)
    cells = sorted([r - min_r, c - min_c] for r, c in raw_cells)
    stars = sorted([r - min_r, c - min_c] for r, c in raw_stars)
    return cells, stars


def parse_abilities(params: dict[str, str]) -> tuple[list[dict[str, Any]], str | None, str | None]:
    """Extract abilities list and level-up ability trigger/effect from template params."""
    abilities: list[dict[str, Any]] = []
    for n in range(1, 10):
        trigger = clean_wiki_text(params.get(f"ability{n}Trigger", ""))
        effects: list[str] = []
        for m in range(1, 10):
            eff = clean_wiki_text(params.get(f"ability{n}Effect{m}", ""))
            if eff:
                effects.append(eff)
        if trigger or effects:
            abilities.append({"trigger": trigger, "effects": effects})

    # Support NItem-style ability keys if present (a1t/a1e1 or ability1Trigger)
    if not abilities:
        for n in range(1, 10):
            trigger = clean_wiki_text(params.get(f"a{n}t", ""))
            effects = []
            for m in range(1, 10):
                eff = clean_wiki_text(params.get(f"a{n}e{m}", ""))
                if eff:
                    effects.append(eff)
            if trigger or effects:
                abilities.append({"trigger": trigger, "effects": effects})

    lvl_trigger = clean_wiki_text(params.get("levelUpAbilityTrigger", "")) or None
    lvl_effect = clean_wiki_text(params.get("levelUpAbilityEffect", "")) or None
    return abilities, lvl_trigger, lvl_effect


def parse_recipes_from_params(params: dict[str, str]) -> list[dict[str, Any]]:
    """Extract all recipe definitions (standard recipe1..16 and NItem Rr1..16)."""
    found: list[dict[str, Any]] = []

    for n in range(1, 17):
        res_name = params.get(f"recipe{n}Result", "").strip()
        if not res_name:
            continue
        ing_names = [
            params.get(f"recipe{n}Ingredient{m}", "").strip()
            for m in range(1, 6)
        ]
        ing_names = [x for x in ing_names if x]
        if len(ing_names) >= 2:
            found.append({"result_name": res_name, "ingredient_names": ing_names})

    for prefix in ("Rr", "Cr"):
        for n in range(1, 17):
            res_name = params.get(f"{prefix}{n}", "").strip()
            if not res_name:
                continue
            ing_names = [
                params.get(f"{prefix}{n}i{m}", "").strip()
                for m in range(1, 6)
            ]
            ing_names = [x for x in ing_names if x]
            if len(ing_names) >= 2:
                found.append({"result_name": res_name, "ingredient_names": ing_names})

    return found


def normalize_purchasable(raw: Any) -> bool:
    """Normalize dirty Cargo purchasable values ('Yes', 'No', 'No4', '') to bool."""
    val = str(raw or "").strip().lower()
    return val in {"yes", "true", "1"}


def normalize_hero(raw: Any) -> str:
    """Normalize hero display name (e.g. 'pepper' -> 'Pepper', 'Hob Gang' -> 'Hob Gang')."""
    text = str(raw or "").strip()
    if not text:
        return "Shared"
    return text.title()


def _parse_int(raw: Any) -> int | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _parse_float(raw: Any) -> float | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return round(float(text), 4)
    except ValueError:
        return None


def build_wikigg_datasets() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fetch and build both wikigg_items.json payload and wikigg_recipes.json list."""
    cargo_rows = fetch_all_cargo_items()
    page_titles = [
        str(row.get("_pageName") or row.get("name") or "").strip()
        for row in cargo_rows
    ]
    wikitext_map = fetch_wikitext_batches(page_titles)

    items_by_slug: dict[str, dict[str, Any]] = {}
    dedup_recipes: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    canonical_name_by_slug: dict[str, str] = {}

    for row in cargo_rows:
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        slug = slugify_name(name)
        canonical_name_by_slug[slug] = name

    for row in cargo_rows:
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        slug = slugify_name(name)
        page_title = str(row.get("_pageName") or name).strip()
        page_info = wikitext_map.get(page_title, {})
        wikitext = page_info.get("wikitext", "")
        rev_ts = page_info.get("timestamp") or None

        _, params = extract_template_params(wikitext)
        cells, stars = parse_grid_from_params(params)
        abilities, lvl_trigger, lvl_effect = parse_abilities(params)
        raw_recipes = parse_recipes_from_params(params)

        item_recipes: list[dict[str, Any]] = []
        for rec in raw_recipes:
            res_name = rec["result_name"]
            res_id = slugify_name(res_name)
            if not res_id:
                continue
            canonical_res_name = canonical_name_by_slug.get(res_id, res_name)
            paired = sorted(
                (slugify_name(ing), canonical_name_by_slug.get(slugify_name(ing), ing))
                for ing in rec["ingredient_names"]
                if slugify_name(ing)
            )
            if len(paired) < 2:
                continue
            ing_slugs = [p[0] for p in paired]
            ing_names = [p[1] for p in paired]
            dedup_key = (res_id, tuple(ing_slugs))
            rec_obj = {
                "result_id": res_id,
                "result_name": canonical_res_name,
                "ingredients": ing_slugs,
                "ingredient_names": ing_names,
            }
            if dedup_key not in dedup_recipes:
                dedup_recipes[dedup_key] = rec_obj
            if res_id == slug and rec_obj not in item_recipes:
                item_recipes.append(rec_obj)

        types = [
            str(row.get(f"type{k}") or "").strip()
            for k in range(1, 5)
            if str(row.get(f"type{k}") or "").strip()
        ]
        hero = normalize_hero(row.get("hero"))
        rarity = str(row.get("rarity") or "").strip()

        items_by_slug[slug] = {
            "id": slug,
            "name": name,
            "page_title": page_title,
            "hero": hero,
            "rarity": rarity,
            "types": types,
            "cost": _parse_int(row.get("cost")),
            "unlock_source": str(row.get("unlockSource") or "").strip(),
            "purchasable": normalize_purchasable(row.get("purchasable")),
            "damage_min": _parse_float(row.get("damageMin")),
            "damage_max": _parse_float(row.get("damageMax")),
            "cooldown": _parse_float(row.get("cooldown")),
            "accuracy": _parse_float(row.get("accuracy")),
            "stamina_cost": _parse_float(row.get("staminaCost")),
            "crit_chance": _parse_float(row.get("critChance")),
            "crit_damage": _parse_float(row.get("critDamage")),
            "cells": cells,
            "stars": stars,
            "abilities": abilities,
            "level_up_trigger": lvl_trigger,
            "level_up_effect": lvl_effect,
            "recipes": sorted(item_recipes, key=lambda r: tuple(r["ingredients"])),
            "revision_timestamp": rev_ts,
        }

    # Build deterministic deduplicated recipe list
    by_result_count = Counter(key[0] for key in dedup_recipes)
    per_result_idx: Counter[str] = Counter()
    recipes_list: list[dict[str, Any]] = []
    for key in sorted(dedup_recipes):
        rec = dedup_recipes[key]
        res_id = rec["result_id"]
        per_result_idx[res_id] += 1
        rec_id = res_id if by_result_count[res_id] == 1 else f"{res_id}__{per_result_idx[res_id]}"
        recipes_list.append(
            {
                "id": rec_id,
                "result_id": res_id,
                "result_name": rec["result_name"],
                "ingredients": rec["ingredients"],
                "ingredient_names": rec["ingredient_names"],
            }
        )

    # Backfill item-level recipes from the complete deduplicated recipe graph
    recipes_by_result: dict[str, list[dict[str, Any]]] = {}
    for rec in recipes_list:
        recipes_by_result.setdefault(rec["result_id"], []).append(rec)
    for slug, item in items_by_slug.items():
        if slug in recipes_by_result:
            item["recipes"] = recipes_by_result[slug]

    sorted_items = dict(sorted(items_by_slug.items()))
    by_hero = dict(sorted(Counter(it["hero"] for it in sorted_items.values()).items()))
    by_rarity = dict(sorted(Counter(it["rarity"] for it in sorted_items.values()).items()))

    items_payload: dict[str, Any] = {
        "metadata": {
            "source": "https://backpackbrawl.wiki.gg/api.php",
            "fetched_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "total_items": len(sorted_items),
            "total_recipes": len(recipes_list),
            "by_hero": by_hero,
            "by_rarity": by_rarity,
        },
        "items": sorted_items,
    }
    return items_payload, recipes_list


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest all Backpack Brawl items and recipes from backpackbrawl.wiki.gg."
    )
    repo_root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--items-out",
        type=Path,
        default=repo_root / "data" / "wikigg_items.json",
    )
    parser.add_argument(
        "--recipes-out",
        type=Path,
        default=repo_root / "data" / "wikigg_recipes.json",
    )
    args = parser.parse_args()

    items_payload, recipes_list = build_wikigg_datasets()
    args.items_out.parent.mkdir(parents=True, exist_ok=True)
    args.recipes_out.parent.mkdir(parents=True, exist_ok=True)

    args.items_out.write_text(
        json.dumps(items_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.recipes_out.write_text(
        json.dumps(recipes_list, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    meta = items_payload["metadata"]
    with_cells = sum(1 for it in items_payload["items"].values() if it["cells"])
    print(
        f"Wrote {meta['total_items']} items ({with_cells} with grid cells) to {args.items_out} "
        f"and {meta['total_recipes']} deduplicated recipes to {args.recipes_out}"
    )


if __name__ == "__main__":
    main()
