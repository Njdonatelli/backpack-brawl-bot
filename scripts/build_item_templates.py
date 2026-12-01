"""Fetch clean Backpack Brawl item icon PNGs from the Fandom Wiki API.

Usage:
    python scripts/build_item_templates.py [--out-dir assets/templates/items_wiki] [--force]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import requests

from backpack_brawl_bot.models.catalog import load_catalog

WIKI_API_URL = "https://backpack-brawl.fandom.com/api.php"
USER_AGENT = "backpack-brawl-bot/1.0 (https://github.com/nicol/backpack-brawl-bot)"

# Non-item prefixes/substrings on the wiki that are UI/hero/badge assets rather than shop items.
_SKIP_PATTERNS = (
    "hero_",
    "portrait",
    "banner",
    "background",
    "wiki",
    "logo",
    "favicon",
    "site-",
    "icon_",
    "button",
    "badge",
    "rank_",
    "chest_",
    "arena_",
)


def normalize_item_id(filename: str) -> str:
    """Convert a wiki filename like 'Wooden_Sword.png' or 'WoodenSword.png' to snake_case."""
    stem = Path(filename).stem
    # Insert underscore between camelCase boundaries (e.g. WoodenSword -> Wooden_Sword)
    stem = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", stem)
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", stem)
    return stem.strip("_").lower()


def _should_skip(filename: str, width: int, height: int) -> bool:
    """Return True if the wiki image is clearly not a shop item icon."""
    lower = filename.lower()
    if not lower.endswith(".png"):
        return True
    if any(pat in lower for pat in _SKIP_PATTERNS):
        return True
    # Skip tiny icons (< 24px) or huge banners/screenshots (> 600px)
    return width < 24 or height < 24 or width > 600 or height > 600


def fetch_all_wiki_images(session: requests.Session) -> list[dict]:
    """Paginate through allimages on backpack-brawl.fandom.com."""
    images: list[dict] = []
    params: dict[str, str | int] = {
        "action": "query",
        "list": "allimages",
        "ailimit": 500,
        "aiprop": "url|size|mime",
        "format": "json",
    }
    while True:
        resp = session.get(WIKI_API_URL, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        batch = data.get("query", {}).get("allimages", [])
        images.extend(batch)
        cont = data.get("continue")
        if not cont or "aicontinue" not in cont:
            break
        params["aicontinue"] = cont["aicontinue"]
    return images


def build_item_templates(
    out_dir: Path,
    *,
    force: bool = False,
    limit: int | None = None,
) -> tuple[int, int, int]:
    """Download Backpack Brawl item PNGs into `out_dir`.

    Returns:
        (downloaded_count, skipped_existing_count, catalog_matched_count)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog()
    catalog_ids = set(catalog.items.keys())

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    all_images = fetch_all_wiki_images(session)
    downloaded = 0
    skipped = 0
    matched_catalog = 0

    for entry in all_images:
        name = entry.get("name", "")
        url = entry.get("url", "")
        width = int(entry.get("width", 0))
        height = int(entry.get("height", 0))
        if not url or _should_skip(name, width, height):
            continue

        item_id = normalize_item_id(name)
        if not item_id:
            continue
        if item_id in catalog_ids:
            matched_catalog += 1

        dest = out_dir / f"{item_id}.png"
        if dest.exists() and not force:
            skipped += 1
            continue

        img_resp = session.get(url, timeout=20)
        img_resp.raise_for_status()
        dest.write_bytes(img_resp.content)
        downloaded += 1

        if limit is not None and (downloaded + skipped) >= limit:
            break

    return downloaded, skipped, matched_catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Backpack Brawl item icons from Fandom Wiki.")
    repo_root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "assets" / "templates" / "items_wiki",
        help="Output directory for downloaded PNGs.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    parser.add_argument("--limit", type=int, default=None, help="Max number of templates to keep.")
    args = parser.parse_args()

    downloaded, skipped, matched = build_item_templates(
        args.out_dir,
        force=args.force,
        limit=args.limit,
    )
    total = len(list(args.out_dir.glob("*.png")))
    print(
        f"items_wiki ready: {total} PNGs "
        f"(downloaded={downloaded}, skipped={skipped}, catalog_matched={matched})"
    )


if __name__ == "__main__":
    main()
