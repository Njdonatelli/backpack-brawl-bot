"""Cross-check wiki.gg rarity list pages (`<Rarity>_Items`) against the ingested item dataset.

Follows the human path Nick uses: `https://backpackbrawl.wiki.gg/wiki/<Rarity>_Items` -> every item
link -> `https://backpackbrawl.wiki.gg/wiki/<Item_Name>`, via the MediaWiki parse API (one request per
rarity page), and reports items linked from rarity pages that `data/wikigg_items.json` is missing.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

WIKI_API_URL = "https://backpackbrawl.wiki.gg/api.php"
USER_AGENT = "Mozilla/5.0 (compatible; backpack-brawl-bot/1.0)"
RARITIES = ("Common", "Rare", "Epic", "Legendary", "Mythic", "Unique", "Relic", "Special")
# Non-item namespaces / hub pages linked from every rarity page.
_SKIP_PREFIXES = ("Category:", "File:", "Template:", "Special:", "Help:", "User:", "Backpack Brawl Wiki")
_SKIP_TITLES = frozenset({f"{r} Items" for r in RARITIES} | {"Items", "Heroes", "Recipes", "Boons", "Main Page"})


def fetch_rarity_links(rarity: str, *, timeout: int = 30) -> list[str]:
    """Return main-namespace page titles linked from `<rarity>_Items`."""
    params = {"action": "parse", "page": f"{rarity}_Items", "prop": "links", "format": "json", "formatversion": "2"}
    url = f"{WIKI_API_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    links = data.get("parse", {}).get("links", [])
    out: list[str] = []
    for link in links:
        title = str(link.get("title") or "")
        if link.get("ns", 0) != 0 or not link.get("exists", True):
            continue
        if not title or title in _SKIP_TITLES or title.startswith(_SKIP_PREFIXES):
            continue
        out.append(title)
    return sorted(set(out))


def audit(items_path: Path, *, delay_s: float = 1.0) -> dict[str, Any]:
    """Compare rarity-page links with ingested item page titles (case-insensitive, hero/nav pages skipped)."""
    payload = json.loads(items_path.read_text(encoding="utf-8"))
    items = payload["items"]
    rows = list(items.values() if isinstance(items, dict) else items)
    known = {str(it.get(k) or "").lower() for it in rows for k in ("page_title", "name")} - {""}
    nav_pages = {str(it.get("hero") or "").lower() for it in rows} | {"item types", "sub item types", "shared"}
    report: dict[str, Any] = {"items_path": str(items_path), "known_titles": len(known), "by_rarity": {}}
    missing_all: set[str] = set()
    for rarity in RARITIES:
        try:
            titles = fetch_rarity_links(rarity)
        except (OSError, ValueError) as exc:
            report["by_rarity"][rarity] = {"error": str(exc)}
            continue
        missing = [t for t in titles if t.lower() not in known and t.lower() not in nav_pages]
        missing_all.update(missing)
        report["by_rarity"][rarity] = {"linked": len(titles), "missing": missing}
        time.sleep(delay_s)
    report["missing_total"] = len(missing_all)
    report["missing"] = sorted(missing_all)
    return report


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=repo_root / "data" / "wikigg_items.json")
    parser.add_argument("--out", type=Path, default=repo_root / "runs" / "audits" / "wiki_rarity_coverage.json")
    args = parser.parse_args()
    report = audit(args.items)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {r: (v.get("linked"), len(v.get("missing", []))) for r, v in report["by_rarity"].items()}
    print(json.dumps({"known": report["known_titles"], "missing_total": report["missing_total"], "by_rarity(linked,missing)": summary}))


if __name__ == "__main__":
    main()
