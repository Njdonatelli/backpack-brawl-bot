"""Ingest all hero, boon, absorb effect, and heist data from backpackbrawl.wiki.gg."""

from __future__ import annotations

import argparse
import html
import json
import re
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from backpack_brawl_bot.models.catalog_builder import slugify_name

WIKI_API_URL = "https://backpackbrawl.wiki.gg/api.php"
FIRECRAWL_SCRAPE_URL = "http://localhost:3002/v1/scrape"
USER_AGENT = "BackpackBrawlBot/1.0 (https://github.com/Njdonatelli/backpack-brawl-bot)"

HERO_NAMES: tuple[str, ...] = (
    "Buzz",
    "Celeste",
    "Chana",
    "Dorf",
    "Enoch",
    "Fern",
    "Harkon",
    "Hob Gang",
    "Kragg",
    "Morrow",
    "Mycella",
    "Nymphedora",
    "Pepper",
    "Ronan",
    "Sage",
    "Tink",
    "Zahir",
)

_BOON_FIELDS = "name,maxlevel,type"
_ABSORB_FIELDS = "name,rarity,type1,type2,type3,type4,hero,unlockSource,effect"
_HEIST_FIELDS = (
    "name,Hero,Step2Condition,Step3Condition,Step4Condition,"
    "Step1NumReward,Step1Reward1,Step1Reward2,"
    "Step2Require1,Step2Require2,Step2NumReward,Step2Reward1,Step2Reward2,"
    "Step3Require1,Step3Require2,Step3Reward1,Step3Reward2,"
    "Step4Require1,Step4Require2,Step4Reward1,Step4Reward2"
)

_LEVEL_ITEM_RE = re.compile(r"^Level(\d+)Item(\d*)$")
_ABILITY_TRIGGER_RE = re.compile(r"^ability(\d+)Trigger$")
_ABILITY_EFFECT_RE = re.compile(r"^ability(\d+)Effect(\d+)$")
_LEVELUP_TRIGGER_RE = re.compile(r"^levelUpAbilityTrigger(\d+)$")
_LEVELUP_EFFECT_RE = re.compile(r"^levelUpAbilityEffect(\d+)$")
_FILE_LINK_RE = re.compile(r"\[\[File:([^|\]]+)(?:\|([^\]]*))?\]\]", re.IGNORECASE)
_ICON_TEMPLATE_RE = re.compile(r"\{\{Icon\|[^|}]+\|([^|}]+)(?:\|[^}]*)?\}\}", re.IGNORECASE)
_WIKI_LINK_RE = re.compile(r"\[\[([^|\]]+)\|([^\]]+)\]\]|\[\[([^\]]+)\]\]")
_HTML_TAG_RE = re.compile(r"</?[^>]+>")


def _fetch_api_json(
    params: dict[str, str],
    *,
    session: requests.Session,
    timeout: int = 25,
) -> dict[str, Any]:
    """Fetch JSON from MediaWiki api.php, falling back to local Firecrawl on 403/network error."""
    try:
        resp = session.get(WIKI_API_URL, params=params, timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        pass

    full_url = f"{WIKI_API_URL}?{urllib.parse.urlencode(params)}"
    fc_resp = session.post(
        FIRECRAWL_SCRAPE_URL,
        json={"url": full_url, "formats": ["rawHtml"], "onlyMainContent": False},
        timeout=max(timeout, 30),
    )
    fc_resp.raise_for_status()
    payload = fc_resp.json()
    raw_html = payload.get("data", {}).get("rawHtml", "")
    # Firecrawl wraps JSON responses in <pre>...</pre> or returns raw JSON text.
    stripped = _HTML_TAG_RE.sub("", raw_html).strip()
    return json.loads(html.unescape(stripped))


def fetch_wikitext_batch(
    titles: list[str],
    *,
    session: requests.Session,
    batch_size: int = 50,
) -> dict[str, dict[str, Any]]:
    """Fetch raw wikitext and revision timestamps for a list of page titles."""
    results: dict[str, dict[str, Any]] = {}
    for start in range(0, len(titles), batch_size):
        chunk = titles[start : start + batch_size]
        data = _fetch_api_json(
            {
                "action": "query",
                "titles": "|".join(chunk),
                "redirects": "1",
                "prop": "revisions",
                "rvprop": "content|timestamp",
                "rvslots": "main",
                "format": "json",
            },
            session=session,
        )
        query = data.get("query", {})
        redirects = {
            r["from"]: r["to"] for r in query.get("redirects", []) if "from" in r and "to" in r
        }
        pages_by_title: dict[str, dict[str, Any]] = {}
        for page in query.get("pages", {}).values():
            title = str(page.get("title") or "")
            missing = "missing" in page or "revisions" not in page
            content = ""
            timestamp: str | None = None
            if not missing:
                rev = page["revisions"][0]
                content = str(rev.get("slots", {}).get("main", {}).get("*", ""))
                timestamp = rev.get("timestamp")
            pages_by_title[title] = {
                "title": title,
                "exists": not missing,
                "content": content,
                "revision_timestamp": timestamp,
            }

        for requested in chunk:
            resolved = redirects.get(requested, requested)
            page_info = pages_by_title.get(
                resolved,
                {
                    "title": resolved,
                    "exists": False,
                    "content": "",
                    "revision_timestamp": None,
                },
            )
            results[requested] = page_info
    return results


def fetch_cargo_table(
    table: str,
    fields: str,
    *,
    session: requests.Session,
    page_limit: int = 500,
) -> list[dict[str, str]]:
    """Fetch all rows from a Cargo table with offset pagination."""
    rows: list[dict[str, str]] = []
    offset = 0
    while True:
        data = _fetch_api_json(
            {
                "action": "cargoquery",
                "tables": table,
                "fields": fields,
                "limit": str(page_limit),
                "offset": str(offset),
                "format": "json",
            },
            session=session,
        )
        batch = [entry.get("title", {}) for entry in data.get("cargoquery", [])]
        rows.extend(batch)
        if len(batch) < page_limit:
            break
        offset += page_limit
    return rows


def extract_template(wikitext: str, template_name: str) -> str | None:
    """Extract the first balanced {{template_name ...}} block from wikitext."""
    match = re.search(r"\{\{\s*" + re.escape(template_name) + r"\b", wikitext)
    if not match:
        return None
    start = match.start()
    depth = 0
    i = start
    while i < len(wikitext) - 1:
        pair = wikitext[i : i + 2]
        if pair == "{{":
            depth += 1
            i += 2
            continue
        if pair == "}}":
            depth -= 1
            i += 2
            if depth == 0:
                return wikitext[start:i]
            continue
        i += 1
    return None


def parse_template_params(template_block: str | None) -> dict[str, str]:
    """Parse top-level key=value parameters inside a MediaWiki template block."""
    if not template_block or not (
        template_block.startswith("{{") and template_block.endswith("}}")
    ):
        return {}
    inner = template_block[2:-2]
    parts: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    bracket_depth = 0
    i = 0
    while i < len(inner):
        pair = inner[i : i + 2]
        if pair == "{{":
            brace_depth += 1
            buf.append(pair)
            i += 2
            continue
        if pair == "}}":
            brace_depth = max(0, brace_depth - 1)
            buf.append(pair)
            i += 2
            continue
        if pair == "[[":
            bracket_depth += 1
            buf.append(pair)
            i += 2
            continue
        if pair == "]]":
            bracket_depth = max(0, bracket_depth - 1)
            buf.append(pair)
            i += 2
            continue
        if inner[i] == "|" and brace_depth == 0 and bracket_depth == 0:
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(inner[i])
        i += 1
    parts.append("".join(buf))

    params: dict[str, str] = {}
    for part in parts[1:]:
        if "=" in part:
            key, val = part.split("=", 1)
            params[key.strip()] = val.strip()
    return params


def clean_wikitext(raw: str) -> str:
    """Convert wiki markup (icons, file spans, links, HTML tags) to clean plain text."""
    text = html.unescape(raw)

    def _replace_file(match: re.Match[str]) -> str:
        filename = match.group(1).strip()
        args = match.group(2) or ""
        if args:
            tokens = [t.strip() for t in args.split("|") if t.strip()]
            # Prefer explicit caption (last non-option token) or alt=...
            for tok in reversed(tokens):
                if not (
                    tok.endswith("px") or tok.startswith(("link=", "alt=", "class="))
                ):
                    return tok
            for tok in tokens:
                if tok.startswith("alt="):
                    return tok[4:].strip()
        return Path(filename).stem

    text = _FILE_LINK_RE.sub(_replace_file, text)
    text = _ICON_TEMPLATE_RE.sub(lambda m: m.group(1).strip(), text)
    text = _WIKI_LINK_RE.sub(
        lambda m: (m.group(2) or m.group(3) or "").strip(),
        text,
    )
    text = text.replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n")
    text = _HTML_TAG_RE.sub("", text)
    text = re.sub(r"'''([^']+)'''", r"\1", text)
    text = re.sub(r"''([^']+)''", r"\1", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _parse_numeric_or_str(val: str | None) -> int | float | str | None:
    if val is None:
        return None
    stripped = val.strip()
    if not stripped:
        return None
    if re.fullmatch(r"-?\d+", stripped):
        return int(stripped)
    if re.fullmatch(r"-?\d+\.\d+", stripped):
        return float(stripped)
    return stripped


def _parse_skins(tabs_raw: str, images_raw: str) -> list[dict[str, str | None]]:
    tab_names = [t.strip() for t in tabs_raw.split(",") if t.strip()] if tabs_raw else []
    image_files = [m.group(1).strip() for m in _FILE_LINK_RE.finditer(images_raw or "")]
    count = max(len(tab_names), len(image_files))
    skins: list[dict[str, str | None]] = []
    for idx in range(count):
        skins.append(
            {
                "name": tab_names[idx] if idx < len(tab_names) else None,
                "image": image_files[idx] if idx < len(image_files) else None,
            }
        )
    return skins


def _parse_lore(wikitext: str) -> dict[str, str | None]:
    match = re.search(r"==\s*Lore\s*==\s*(.*?)(?=\n==|\Z)", wikitext, re.DOTALL)
    if not match:
        return {"tagline": None, "description": None}
    section = match.group(1).strip()
    tagline: str | None = None
    tagline_match = re.match(r"'''(.+?)'''\s*(.*)", section, re.DOTALL)
    if tagline_match:
        tagline = clean_wikitext(tagline_match.group(1))
        desc_raw = tagline_match.group(2).strip()
        description = clean_wikitext(desc_raw) if desc_raw else None
    else:
        description = clean_wikitext(section) if section else None
    return {"tagline": tagline, "description": description}


def parse_hero_page(name: str, page_info: dict[str, Any]) -> dict[str, Any]:
    """Parse a single hero page into structured metadata."""
    hero_id = slugify_name(name)
    exists = bool(page_info.get("exists"))
    content = str(page_info.get("content") or "")
    rev_ts = page_info.get("revision_timestamp")

    if not exists or not content:
        return {
            "id": hero_id,
            "name": name,
            "wiki_page_exists": False,
            "revision_timestamp": rev_ts,
            "purchase_price": None,
            "release_date": None,
            "start_of_combat_stat": None,
            "start_of_combat_value": None,
            "skins": [],
            "lore": {"tagline": None, "description": None},
            "level_unlocks": {},
            "rank_unlocks": {"silver": None, "gold": None, "emerald": None},
        }

    ib = parse_template_params(extract_template(content, "Infobox Hero"))
    lt = parse_template_params(extract_template(content, "LevelTable"))
    rt = parse_template_params(extract_template(content, "RankTable"))

    # Group Level2..Level10 unlocks in deterministic order
    raw_levels: dict[int, list[tuple[int, str]]] = {}
    for key, val in lt.items():
        if not val:
            continue
        m = _LEVEL_ITEM_RE.match(key)
        if m:
            lvl = int(m.group(1))
            sub = int(m.group(2)) if m.group(2) else 0
            raw_levels.setdefault(lvl, []).append((sub, val))
    level_unlocks: dict[str, list[str]] = {
        str(lvl): [item for _, item in sorted(items)]
        for lvl, items in sorted(raw_levels.items())
    }

    start_stat = lt.get("StartOfCombatStat") or ib.get("Start Of Combat") or None
    start_val = _parse_numeric_or_str(lt.get("StartOfCombatValue"))

    return {
        "id": hero_id,
        "name": ib.get("title") or name,
        "wiki_page_exists": True,
        "revision_timestamp": rev_ts,
        "purchase_price": ib.get("Purchase Price") or None,
        "release_date": ib.get("Release Date") or None,
        "start_of_combat_stat": start_stat,
        "start_of_combat_value": start_val,
        "skins": _parse_skins(ib.get("tabs", ""), ib.get("images", "")),
        "lore": _parse_lore(content),
        "level_unlocks": level_unlocks,
        "rank_unlocks": {
            "silver": rt.get("SilverItem") or None,
            "gold": rt.get("GoldItem") or None,
            "emerald": rt.get("EmeraldItem") or None,
        },
    }


def parse_shared_page(page_info: dict[str, Any]) -> dict[str, Any]:
    """Parse the Shared (Shared Items) page."""
    content = str(page_info.get("content") or "")
    intro_match = re.match(r"(.*?)(?=\n==|\Z)", content, re.DOTALL)
    intro = clean_wikitext(intro_match.group(1)) if intro_match else None
    return {
        "id": "shared",
        "name": "Shared",
        "wiki_title": page_info.get("title") or "Shared Items",
        "wiki_page_exists": bool(page_info.get("exists")),
        "revision_timestamp": page_info.get("revision_timestamp"),
        "description": intro or None,
    }


def parse_boon(cargo_row: dict[str, str], page_info: dict[str, Any]) -> dict[str, Any]:
    """Combine Cargo Boon row with parsed {{Boon}} wikitext abilities."""
    name = str(cargo_row.get("name") or "").strip()
    boon_id = slugify_name(name)
    content = str(page_info.get("content") or "")
    bp = parse_template_params(extract_template(content, "Boon"))

    event_status: str | None = None
    if "{{Past Event Item}}" in content:
        event_status = "past_event"
    elif "{{Event Item}}" in content:
        event_status = "current_event"

    # Standard abilities: ability1..NTrigger + ability1..NEffect1..M
    ability_triggers: dict[int, str] = {}
    ability_effects: dict[int, list[tuple[int, str]]] = {}
    lvl_triggers: dict[int, str] = {}
    lvl_effects: dict[int, str] = {}

    for key, val in bp.items():
        if not val:
            continue
        if m := _ABILITY_TRIGGER_RE.match(key):
            ability_triggers[int(m.group(1))] = clean_wikitext(val)
        elif m := _ABILITY_EFFECT_RE.match(key):
            ability_effects.setdefault(int(m.group(1)), []).append(
                (int(m.group(2)), clean_wikitext(val))
            )
        elif m := _LEVELUP_TRIGGER_RE.match(key):
            lvl_triggers[int(m.group(1))] = clean_wikitext(val)
        elif m := _LEVELUP_EFFECT_RE.match(key):
            lvl_effects[int(m.group(1))] = clean_wikitext(val)

    abilities: list[dict[str, Any]] = []
    for idx in sorted(set(ability_triggers) | set(ability_effects)):
        effects = [eff for _, eff in sorted(ability_effects.get(idx, []))]
        abilities.append(
            {
                "trigger": ability_triggers.get(idx),
                "effects": effects,
            }
        )

    level_up_abilities: list[dict[str, Any]] = []
    for lvl in sorted(set(lvl_triggers) | set(lvl_effects)):
        level_up_abilities.append(
            {
                "level": lvl,
                "trigger": lvl_triggers.get(lvl),
                "effect": lvl_effects.get(lvl),
            }
        )

    boon_type = str(cargo_row.get("type") or bp.get("type") or "").strip()
    seasons = [s.strip() for s in boon_type.split(",") if s.strip()] if boon_type else []
    max_level_raw = cargo_row.get("maxlevel") or bp.get("maxlevel")
    max_level = int(max_level_raw) if max_level_raw and max_level_raw.isdigit() else None

    return {
        "id": boon_id,
        "name": name,
        "max_level": max_level,
        "type": boon_type or None,
        "seasons": seasons,
        "table": bp.get("table") or None,
        "event_status": event_status,
        "revision_timestamp": page_info.get("revision_timestamp"),
        "abilities": abilities,
        "level_up_abilities": level_up_abilities,
    }


def parse_absorb_effect(row: dict[str, str]) -> dict[str, Any]:
    """Normalize a Cargo Absorb_Effects row."""
    name = str(row.get("name") or "").strip()
    types = [
        str(row.get(f"type{i}") or "").strip()
        for i in range(1, 5)
        if str(row.get(f"type{i}") or "").strip()
    ]
    raw_unlock = str(row.get("unlockSource") or "").strip()
    raw_effect = str(row.get("effect") or "").strip()
    return {
        "id": slugify_name(name),
        "name": name,
        "rarity": str(row.get("rarity") or "").strip() or None,
        "types": types,
        "hero": str(row.get("hero") or "").strip() or None,
        "unlock_source": clean_wikitext(raw_unlock) if raw_unlock else None,
        "effect": clean_wikitext(raw_effect) if raw_effect else "",
    }


def parse_heist(row: dict[str, str]) -> dict[str, Any]:
    """Normalize a Cargo Heist row into structured 4-step progression."""
    name = str(row.get("name") or "").strip()

    def _non_empty(*keys: str) -> list[str]:
        return [str(row.get(k) or "").strip() for k in keys if str(row.get(k) or "").strip()]

    steps: list[dict[str, Any]] = [
        {
            "step": 1,
            "condition": None,
            "requires": [],
            "num_reward": _parse_numeric_or_str(row.get("Step1NumReward")),
            "rewards": _non_empty("Step1Reward1", "Step1Reward2"),
        },
        {
            "step": 2,
            "condition": str(row.get("Step2Condition") or "").strip() or None,
            "requires": _non_empty("Step2Require1", "Step2Require2"),
            "num_reward": _parse_numeric_or_str(row.get("Step2NumReward")),
            "rewards": _non_empty("Step2Reward1", "Step2Reward2"),
        },
        {
            "step": 3,
            "condition": str(row.get("Step3Condition") or "").strip() or None,
            "requires": _non_empty("Step3Require1", "Step3Require2"),
            "num_reward": None,
            "rewards": _non_empty("Step3Reward1", "Step3Reward2"),
        },
        {
            "step": 4,
            "condition": str(row.get("Step4Condition") or "").strip() or None,
            "requires": _non_empty("Step4Require1", "Step4Require2"),
            "num_reward": None,
            "rewards": _non_empty("Step4Reward1", "Step4Reward2"),
        },
    ]

    return {
        "id": slugify_name(name),
        "name": name,
        "hero": str(row.get("Hero") or "").strip() or None,
        "steps": steps,
    }


def ingest_all() -> dict[str, Any]:
    """Fetch and parse all hero, shared, boon, absorb effect, and heist records."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # 1. Fetch all 17 heroes + Shared
    hero_and_shared_pages = fetch_wikitext_batch(
        [*HERO_NAMES, "Shared"],
        session=session,
    )
    heroes_list = [parse_hero_page(name, hero_and_shared_pages[name]) for name in HERO_NAMES]
    heroes = {h["id"]: h for h in sorted(heroes_list, key=lambda x: x["id"])}
    shared = parse_shared_page(hero_and_shared_pages["Shared"])

    # 2. Fetch Cargo Boon + all Boon wikitext pages
    boon_rows = fetch_cargo_table("Boon", _BOON_FIELDS, session=session)
    boon_titles = [str(row.get("name") or "").strip() for row in boon_rows if row.get("name")]
    boon_pages = fetch_wikitext_batch(boon_titles, session=session)
    boons_list = [
        parse_boon(row, boon_pages.get(str(row.get("name") or "").strip(), {}))
        for row in boon_rows
        if row.get("name")
    ]
    boons = {b["id"]: b for b in sorted(boons_list, key=lambda x: x["id"])}

    # 3. Fetch Cargo Absorb_Effects
    absorb_rows = fetch_cargo_table("Absorb_Effects", _ABSORB_FIELDS, session=session)
    absorbs_list = [parse_absorb_effect(row) for row in absorb_rows if row.get("name")]
    absorb_effects = {a["id"]: a for a in sorted(absorbs_list, key=lambda x: x["id"])}

    # 4. Fetch Cargo Heist
    heist_rows = fetch_cargo_table("Heist", _HEIST_FIELDS, session=session)
    heists_list = [parse_heist(row) for row in heist_rows if row.get("name")]
    heists = {h["id"]: h for h in sorted(heists_list, key=lambda x: x["id"])}

    return {
        "metadata": {
            "source": WIKI_API_URL,
            "fetched_at": datetime.now(UTC).isoformat(),
            "total_heroes": len(heroes),
            "heroes_with_wiki_page": sum(1 for h in heroes.values() if h["wiki_page_exists"]),
            "has_shared": bool(shared["wiki_page_exists"]),
            "total_boons": len(boons),
            "total_absorb_effects": len(absorb_effects),
            "total_heists": len(heists),
        },
        "heroes": heroes,
        "shared": shared,
        "boons": boons,
        "absorb_effects": absorb_effects,
        "heists": heists,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest hero, boon, absorb effect, and heist data from backpackbrawl.wiki.gg."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "wikigg_heroes.json",
        help="Destination JSON path (default: data/wikigg_heroes.json)",
    )
    args = parser.parse_args()

    payload = ingest_all()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    meta = payload["metadata"]
    print(
        f"Wrote {args.output} | heroes={meta['total_heroes']} "
        f"(wiki_pages={meta['heroes_with_wiki_page']}), "
        f"shared={meta['has_shared']}, boons={meta['total_boons']}, "
        f"absorb_effects={meta['total_absorb_effects']}, heists={meta['total_heists']}"
    )


if __name__ == "__main__":
    main()
