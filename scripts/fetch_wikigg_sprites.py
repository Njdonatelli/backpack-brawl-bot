"""Fetch official transparent item & bag PNG sprites from backpackbrawl.wiki.gg."""

from __future__ import annotations

import concurrent.futures
import json
import re
from pathlib import Path

import requests

WIKI_API_URL = "https://backpackbrawl.wiki.gg/api.php"
USER_AGENT = "backpack-brawl-bot/1.0 (https://github.com/nicol/backpack-brawl-bot)"


def normalize_id(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", stem)
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", stem)
    return stem.strip("_").lower()


def fetch_all_images(session: requests.Session) -> list[dict]:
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
        images.extend(data.get("query", {}).get("allimages", []))
        cont = data.get("continue")
        if not cont or "aicontinue" not in cont:
            break
        params["aicontinue"] = cont["aicontinue"]
    return images


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    out_dir = repo / "assets" / "templates" / "items_wikigg"
    out_dir.mkdir(parents=True, exist_ok=True)

    items_json = json.loads((repo / "data" / "wikigg_items.json").read_text(encoding="utf-8"))
    catalog_ids = set(items_json.get("items", {}).keys())

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    all_imgs = fetch_all_images(session)

    tasks: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for entry in all_imgs:
        name = str(entry.get("name", ""))
        url = str(entry.get("url", ""))
        mime = str(entry.get("mime", ""))
        w = int(entry.get("width", 0))
        h = int(entry.get("height", 0))
        if not url or "png" not in mime.lower():
            continue
        if w < 60 or h < 60 or w > 900 or h > 900:
            continue
        iid = normalize_id(name)
        if not iid or iid in seen:
            continue
        is_bag_name = any(k in iid for k in ("bag", "pack", "pouch", "sack", "satchel", "quiver", "belt"))
        if iid not in catalog_ids and not is_bag_name:
            continue
        seen.add(iid)
        dest = out_dir / f"{iid}.png"
        if not dest.exists():
            tasks.append((url, dest))

    def _dl(pair: tuple[str, Path]) -> bool:
        url, dest = pair
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return True
        except Exception:
            return False

    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for res in pool.map(_dl, tasks):
            if res:
                ok += 1

    total = len(list(out_dir.glob("*.png")))
    print(f"Downloaded {ok}/{len(tasks)} new sprites; total in {out_dir}: {total}")


if __name__ == "__main__":
    main()
