"""Ingest all 19 heroes and all official item pages from backpackbrawl.com.

Also optionally backfills empty `cells`, `stars`, `abilities`, and combat stats
for `{{NItem}}` stub pages in `data/wikigg_items.json` (which link to
`backpackbrawl.com/items/<slug>/` via `Template:OffiPage`).
"""

from __future__ import annotations

import argparse
import html as html_mod
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

BASE_URL = "https://www.backpackbrawl.com"
USER_AGENT = "Mozilla/5.0 (compatible; backpack-brawl-bot/1.0)"

_HERO_SLUGS_RE = re.compile(r"/heroes/([a-z0-9-]+)/")
_ITEM_SLUGS_RE = re.compile(r"/items/([a-z0-9-]+)/")
_GRID_CELL_RE = re.compile(
    r'<div class="cell (item|star)" style="grid-area:\s*(\d+)\s*/\s*(\d+);?"',
    re.IGNORECASE,
)
_STAT_PAIR_RE = re.compile(
    r"<dt[^>]*>(.*?)</dt>\s*<dd[^>]*>(.*?)</dd>",
    re.DOTALL | re.IGNORECASE,
)
_EFFECT_BLOCK_RE = re.compile(
    r'<div class="effect-text[^"]*"[^>]*>(.*?)</div>',
    re.DOTALL | re.IGNORECASE,
)
_CRAFT_RE = re.compile(
    r"<span[^>]*>\s*Craft:\s*</span>\s*(.*?)</p>",
    re.DOTALL | re.IGNORECASE,
)
_H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.DOTALL | re.IGNORECASE)
_META_LINE_RE = re.compile(
    r'<p[^>]*class="[^"]*text-bb-(?:cream|sand)[^"]*"[^>]*>(.*?)</p>',
    re.DOTALL | re.IGNORECASE,
)
_IMG_ALT_RE = re.compile(r'<img[^>]*alt="([^"]+)"[^>]*>', re.IGNORECASE)
_DATA_TIP_RE = re.compile(
    r'<span[^>]*data-tip="([^"]+)"[^>]*>.*?</span>',
    re.DOTALL | re.IGNORECASE,
)
_TAG_RE = re.compile(r"<[^>]+>")


def slug_to_id(slug: str) -> str:
    """Convert a hyphenated URL slug into a snake_case item/hero ID."""
    return re.sub(r"[^a-z0-9]+", "_", slug.strip().lower()).strip("_")


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject any HTTP redirect that downgrades away from HTTPS (e.g. file:// or http://)."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme.lower() != "https":
            raise urllib.error.URLError(f"Blocked non-HTTPS redirect to {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_HTTPS_OPENER = urllib.request.build_opener(_HttpsOnlyRedirectHandler)


def fetch_html(url: str, *, retries: int = 3, timeout: int = 20) -> str:
    """Fetch raw HTML from an HTTPS `url` with exponential backoff retries."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Refusing non-HTTPS URL: {url!r}")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with _HTTPS_OPENER.open(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            time.sleep(0.35 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + replace so interrupted runs never corrupt data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _extract_primary_div_block(raw_html: str, class_prefix: str, start_idx: int = 0) -> str:
    """Return the first `<div ... class="...{class_prefix}...">...</div>` block with balanced nesting."""
    m = re.search(
        rf'<div\b[^>]*class="[^"]*{re.escape(class_prefix)}[^"]*"[^>]*>',
        raw_html[start_idx:],
        re.IGNORECASE,
    )
    if not m:
        return ""
    block_start = start_idx + m.start()
    pos = start_idx + m.end()
    depth = 1
    div_tag_re = re.compile(r"<(/?)div\b[^>]*>", re.IGNORECASE)
    for dm in div_tag_re.finditer(raw_html, pos):
        if dm.group(1) == "/":
            depth -= 1
            if depth == 0:
                return raw_html[block_start : dm.end()]
        else:
            depth += 1
    return raw_html[block_start : min(len(raw_html), block_start + 8000)]


def strip_html_with_icons(fragment: str) -> str:
    """Strip HTML tags while preserving `data-tip` / `alt` icon names in brackets."""
    text = _DATA_TIP_RE.sub(lambda m: f" [{m.group(1).strip()}] ", fragment)
    text = _IMG_ALT_RE.sub(lambda m: f" [{m.group(1).strip()}] ", text)
    text = _TAG_RE.sub(" ", text)
    text = html_mod.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.:;%)])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    return text


class _SimpleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "svg", "head"):
            self._skip += 1
        elif tag == "img":
            alt = dict(attrs).get("alt") or ""
            if alt:
                self.parts.append(f"[{alt}]")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "svg", "head"):
            self._skip = max(0, self._skip - 1)

    def handle_data(self, data: str) -> None:
        if self._skip == 0:
            cleaned = data.strip()
            if cleaned:
                self.parts.append(cleaned)


def _extract_plain_text(raw_html: str) -> str:
    parser = _SimpleTextParser()
    parser.feed(raw_html)
    return " ".join(parser.parts)


def _parse_float(raw: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", raw)
    return float(m.group(0)) if m else None


def parse_effect_abilities(effect_html: str) -> list[dict[str, Any]]:
    """Parse `<div class='effect-text'>` HTML into structured trigger/effects entries."""
    abilities: list[dict[str, Any]] = []
    token_re = re.compile(r"<(p|ul)\b[^>]*>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
    li_re = re.compile(r"<li\b[^>]*>(.*?)</li>", re.DOTALL | re.IGNORECASE)

    pending_trigger: str | None = None
    for match in token_re.finditer(effect_html):
        tag = match.group(1).lower()
        body = match.group(2)
        if tag == "p":
            txt = strip_html_with_icons(body)
            if not txt:
                continue
            if txt.endswith(":"):
                if pending_trigger:
                    abilities.append({"trigger": pending_trigger, "effects": []})
                pending_trigger = txt[:-1].strip()
            else:
                if pending_trigger:
                    abilities.append({"trigger": pending_trigger, "effects": [txt]})
                    pending_trigger = None
                else:
                    abilities.append({"trigger": "", "effects": [txt]})
        elif tag == "ul":
            items = [
                strip_html_with_icons(li.group(1))
                for li in li_re.finditer(body)
            ]
            items = [x for x in items if x]
            if items:
                abilities.append({"trigger": pending_trigger or "", "effects": items})
                pending_trigger = None
    if pending_trigger:
        abilities.append({"trigger": pending_trigger, "effects": []})

    if not abilities:
        fallback = strip_html_with_icons(effect_html)
        if fallback:
            abilities.append({"trigger": "", "effects": [fallback]})
    return abilities


def parse_item_page(slug: str, raw_html: str) -> dict[str, Any]:
    """Parse an official `backpackbrawl.com/items/<slug>/` HTML page."""
    item_id = slug_to_id(slug)

    h1_m = _H1_RE.search(raw_html)
    name = strip_html_with_icons(h1_m.group(1)) if h1_m else slug.replace("-", " ").title()

    # Breadcrumb hero (e.g. "Item library / Tink" or "Item library / Shared")
    bc_m = re.search(
        r"Item library\s*</span>\s*<span[^>]*>/</span>\s*(?:<a[^>]*>)?\s*([^<]+)",
        raw_html,
        re.IGNORECASE,
    )
    if not bc_m:
        bc_m = re.search(r"Item library.*?/\s*([A-Za-z][A-Za-z '\-]+?)(?:<|\s{2,})", raw_html, re.DOTALL)
    hero = html_mod.unescape(bc_m.group(1)).strip() if bc_m else "Shared"

    # Subtitle line: "Epic · Part · Accessory"
    rarity = "Common"
    types: list[str] = []
    known_rarities = ("Common", "Rare", "Epic", "Legendary", "Mythic", "Unique", "Relic", "Special")
    plain = _extract_plain_text(raw_html)
    sub_m = re.search(
        r"\b(" + "|".join(known_rarities) + r")\s*·\s*([^\n]+?)(?:\s+\d+\s+\[Gold\]|\s+\[Cooldown\]|\s+\[Damage\]|\s+1×|\s+2×|\s+3×|\s+4×)",
        plain,
    )
    if sub_m:
        rarity = sub_m.group(1).strip()
        raw_types = [t.strip() for t in sub_m.group(2).split("·") if t.strip()]
        # Trim anything after cost/icon tokens if the regex ran wide
        types = [t for t in raw_types if "[" not in t and len(t) <= 32]

    # Cost
    cost = 0
    cost_m = re.search(r"\b(\d+)\s+\[Gold\]", plain[:2500])
    if cost_m:
        cost = int(cost_m.group(1))

    # Combat stats from <dt>/<dd> scoped strictly to the primary item card (between <h1> and effect-text/shape-grid)
    damage_min: float | None = None
    damage_max: float | None = None
    cooldown: float | None = None
    accuracy: float | None = None
    stamina_cost: float | None = None
    crit_chance: float | None = None
    crit_damage: float | None = None

    stats_start = h1_m.end() if h1_m else 0
    end_candidates = [
        idx
        for idx in (
            raw_html.find('class="effect-text', stats_start),
            raw_html.find('class="shape-grid', stats_start),
            raw_html.find("Level bonus", stats_start),
        )
        if idx != -1
    ]
    stats_end = min(end_candidates) if end_candidates else min(len(raw_html), stats_start + 5000)
    stats_region = raw_html[stats_start:stats_end]

    for dt_raw, dd_raw in _STAT_PAIR_RE.findall(stats_region):
        label = strip_html_with_icons(dt_raw).lower()
        val = strip_html_with_icons(dd_raw)
        if "damage" in label and "crit" not in label:
            rng = re.search(r"(\d+(?:\.\d+)?)\s*[–\-]\s*(\d+(?:\.\d+)?)", val)
            if rng:
                damage_min = float(rng.group(1))
                damage_max = float(rng.group(2))
            else:
                v = _parse_float(val)
                if v is not None:
                    damage_min = damage_max = v
        elif "cooldown" in label:
            cooldown = _parse_float(val)
        elif "accuracy" in label:
            accuracy = _parse_float(val)
        elif "stamina" in label:
            stamina_cost = _parse_float(val)
        elif "crit chance" in label:
            crit_chance = _parse_float(val)
        elif "crit damage" in label:
            crit_damage = _parse_float(val)

    # Grid cells and stars scoped strictly to the primary `shape-grid` div so any secondary
    # craft/related mini-grid elsewhere on the page can never corrupt the item's footprint.
    shape_grid_html = _extract_primary_div_block(raw_html, "shape-grid", stats_start)
    if not shape_grid_html:
        shape_grid_html = _extract_primary_div_block(raw_html, "shape-grid", 0)
    raw_cells: list[tuple[int, int]] = []
    raw_stars: list[tuple[int, int]] = []
    for kind, r_s, c_s in _GRID_CELL_RE.findall(shape_grid_html):
        r, c = int(r_s), int(c_s)
        if kind.lower() == "item":
            raw_cells.append((r, c))
        else:
            raw_stars.append((r, c))

    cells: list[list[int]] = []
    stars: list[list[int]] = []
    if raw_cells:
        min_r = min(r for r, _ in raw_cells)
        min_c = min(c for _, c in raw_cells)
        cells = sorted([r - min_r, c - min_c] for r, c in raw_cells)
        stars = sorted([r - min_r, c - min_c] for r, c in raw_stars)

    # Abilities
    abilities: list[dict[str, Any]] = []
    eff_m = _EFFECT_BLOCK_RE.search(raw_html)
    if eff_m:
        abilities = parse_effect_abilities(eff_m.group(1))

    # Craft recipe (if item is crafted)
    craft_ingredients: list[str] = []
    craft_m = _CRAFT_RE.search(raw_html)
    if craft_m:
        craft_txt = strip_html_with_icons(craft_m.group(1))
        craft_ingredients = [p.strip() for p in craft_txt.split("+") if p.strip()]

    # Level bonus summary (short text)
    level_bonus = ""
    lb_m = re.search(r"Level bonus\s+(.+?)\s+(?:Lv 5|All 15 levels|Craft:|Balance history|Where to get)", plain)
    if lb_m:
        level_bonus = lb_m.group(1).strip()

    # Latest balance patch date/version if present
    latest_patch = ""
    patch_m = re.search(r"Balance history\s+(v\d+\.\d+(?:\.\d+)?\s+[A-Z][a-z]+\s+\d+,\s+\d{4})", plain)
    if patch_m:
        latest_patch = patch_m.group(1).strip()

    return {
        "id": item_id,
        "slug": slug,
        "name": name,
        "url": f"{BASE_URL}/items/{slug}/",
        "hero": hero,
        "rarity": rarity,
        "types": types,
        "cost": cost,
        "damage_min": damage_min,
        "damage_max": damage_max,
        "cooldown": cooldown,
        "accuracy": accuracy,
        "stamina_cost": stamina_cost,
        "crit_chance": crit_chance,
        "crit_damage": crit_damage,
        "cells": cells,
        "stars": stars,
        "abilities": abilities,
        "craft_ingredients": craft_ingredients,
        "level_bonus": level_bonus,
        "latest_patch": latest_patch,
    }


def _extract_section_item_slugs(raw_html: str, heading: str) -> list[str]:
    """Extract ordered item slugs inside the first `<ul>...</ul>` after `heading`."""
    idx = raw_html.find(heading)
    if idx == -1:
        return []
    ul_start = raw_html.find("<ul", idx)
    if ul_start == -1 or ul_start - idx > 1500:
        return []
    ul_end = raw_html.find("</ul>", ul_start)
    if ul_end == -1:
        return []
    segment = raw_html[ul_start:ul_end]
    return list(dict.fromkeys(_ITEM_SLUGS_RE.findall(segment)))


def parse_hero_page(slug: str, raw_html: str) -> dict[str, Any]:
    """Parse an official `backpackbrawl.com/heroes/<slug>/` HTML page."""
    hero_id = slug_to_id(slug)
    h1_m = _H1_RE.search(raw_html)
    name = strip_html_with_icons(h1_m.group(1)) if h1_m else slug.replace("-", " ").title()
    plain = _extract_plain_text(raw_html)

    # Extract hero spotlight header block
    spotlight = ""
    sp_idx = plain.find("Hero spotlight")
    sb_idx = plain.find("Starting backpack")
    if sp_idx != -1 and sb_idx != -1 and sb_idx > sp_idx:
        spotlight = plain[sp_idx + len("Hero spotlight") : sb_idx].strip()

    starting_backpack = [
        slug_to_id(s) for s in _extract_section_item_slugs(raw_html, "Starting backpack")
    ]
    # Note: starting backpack can contain duplicates (e.g. 2x Spore); capture all occurrences
    sb_start = raw_html.find("Starting backpack")
    if sb_start != -1:
        ul_s = raw_html.find("<ul", sb_start)
        ul_e = raw_html.find("</ul>", ul_s) if ul_s != -1 else -1
        if ul_s != -1 and ul_e != -1 and ul_s - sb_start < 600:
            starting_backpack = [slug_to_id(s) for s in _ITEM_SLUGS_RE.findall(raw_html[ul_s:ul_e])]

    shop_items = [slug_to_id(s) for s in _extract_section_item_slugs(raw_html, "Shop items")]
    unique_items = [slug_to_id(s) for s in _extract_section_item_slugs(raw_html, "Unique items")]
    craftable_items = [
        slug_to_id(s) for s in _extract_section_item_slugs(raw_html, "Craftable items")
    ]
    other_items = [slug_to_id(s) for s in _extract_section_item_slugs(raw_html, "Other items")]
    all_page_items = sorted({slug_to_id(s) for s in _ITEM_SLUGS_RE.findall(raw_html)})

    return {
        "id": hero_id,
        "slug": slug,
        "name": name,
        "url": f"{BASE_URL}/heroes/{slug}/",
        "spotlight": spotlight,
        "starting_backpack": starting_backpack,
        "shop_items": shop_items,
        "unique_items": unique_items,
        "craftable_items": craftable_items,
        "other_items": other_items,
        "all_page_items": all_page_items,
    }


def backfill_wikigg_items(
    wikigg_path: Path,
    official_items: dict[str, dict[str, Any]],
) -> tuple[int, int]:
    """Backfill empty `cells`/`stars`/`abilities`/stats in `wikigg_items.json` from official data."""
    data = json.loads(wikigg_path.read_text(encoding="utf-8"))
    items: dict[str, dict[str, Any]] = data.get("items", {})
    filled_cells = 0
    filled_abilities = 0

    for item_id, entry in items.items():
        off = official_items.get(item_id)
        if not off:
            continue
        if not entry.get("cells") and off.get("cells"):
            entry["cells"] = off["cells"]
            entry["stars"] = off["stars"]
            filled_cells += 1
        if not entry.get("abilities") and off.get("abilities"):
            entry["abilities"] = off["abilities"]
            filled_abilities += 1
        for field in (
            "damage_min",
            "damage_max",
            "cooldown",
            "accuracy",
            "stamina_cost",
            "crit_chance",
            "crit_damage",
        ):
            if entry.get(field) is None and off.get(field) is not None:
                entry[field] = off[field]

    if filled_cells or filled_abilities:
        meta = data.setdefault("metadata", {})
        meta["official_backfill_at"] = datetime.now(UTC).isoformat()
        meta["official_backfill_cells"] = filled_cells
        meta["official_backfill_abilities"] = filled_abilities
        _write_json_atomic(wikigg_path, data)
    return filled_cells, filled_abilities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "official_encyclopedia.json",
    )
    parser.add_argument("--backfill-wikigg", action="store_true")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Exit 0 even if some hero/item pages failed to fetch.",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    heroes_index_html = fetch_html(f"{BASE_URL}/heroes/")
    hero_slugs = sorted(set(_HERO_SLUGS_RE.findall(heroes_index_html)))
    items_index_html = fetch_html(f"{BASE_URL}/items/")
    item_slugs = sorted(set(_ITEM_SLUGS_RE.findall(items_index_html)))
    print(f"Discovered {len(hero_slugs)} heroes and {len(item_slugs)} items on backpackbrawl.com")

    heroes: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(hero_slugs) or 1)) as pool:
        futs = {
            pool.submit(fetch_html, f"{BASE_URL}/heroes/{slug}/"): slug
            for slug in hero_slugs
        }
        for fut in as_completed(futs):
            slug = futs[fut]
            try:
                rec = parse_hero_page(slug, fut.result())
                heroes[rec["id"]] = rec
            except (RuntimeError, ValueError, KeyError, OSError) as exc:
                errors.append(f"hero/{slug}: {exc}")

    items: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(fetch_html, f"{BASE_URL}/items/{slug}/"): slug
            for slug in item_slugs
        }
        for done, fut in enumerate(as_completed(futs), start=1):
            slug = futs[fut]
            try:
                rec = parse_item_page(slug, fut.result())
                items[rec["id"]] = rec
            except (RuntimeError, ValueError, KeyError, OSError) as exc:
                errors.append(f"{slug}: {exc}")
            if done % 250 == 0 or done == len(item_slugs):
                print(f"  parsed {done}/{len(item_slugs)} items ({time.monotonic() - t0:.1f}s)")

    payload = {
        "metadata": {
            "source": BASE_URL,
            "fetched_at": datetime.now(UTC).isoformat(),
            "total_heroes": len(heroes),
            "total_items": len(items),
            "errors": errors,
        },
        "heroes": dict(sorted(heroes.items())),
        "items": dict(sorted(items.items())),
    }
    _write_json_atomic(args.out, payload)
    print(
        f"Saved {len(heroes)} heroes and {len(items)} items to {args.out} "
        f"({len(errors)} errors, {time.monotonic() - t0:.1f}s)"
    )

    if args.backfill_wikigg:
        wikigg_path = Path(__file__).resolve().parents[1] / "data" / "wikigg_items.json"
        fc, fa = backfill_wikigg_items(wikigg_path, items)
        print(f"Backfilled wikigg_items.json: +{fc} cells, +{fa} abilities")

    if errors and not args.allow_partial:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
