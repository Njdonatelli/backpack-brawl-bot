"""Extract crisp alpha-masked item sprites and inventory TextAssets/MonoBehaviours from local split-APKs."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import UnityPy

from backpack_brawl_bot.models.catalog_builder import load_full_catalog

APK_DIR = Path(r"C:\Users\nicol\GitHub\backpack-brawl-bot\.local_apk\8.0.11")
OUT_DIR = Path(r"C:\Users\nicol\GitHub\backpack-brawl-bot\assets\templates\items_apk")


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _tight_crop_rgba(pil_img: Any) -> Any:
    rgba = pil_img.convert("RGBA")
    arr = np.array(rgba)
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 15)
    if ys.size == 0 or xs.size == 0:
        return None
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    return rgba.crop((x1, y1, x2, y2))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat = load_full_catalog()

    # Build lookup maps from normalized name/id -> canonical item_id
    exact_map: dict[str, str] = {}
    for item_id, item in cat.items.items():
        exact_map[_norm_key(item_id)] = item_id
        if item.name:
            exact_map[_norm_key(item.name)] = item_id

    apks = sorted(APK_DIR.glob("*.apk"))
    if not apks:
        raise FileNotFoundError(f"No APKs found in {APK_DIR}")

    sprites_seen = 0
    tex2d_seen = 0
    text_assets: list[str] = []
    monobehaviour_count = 0
    matched: dict[str, dict[str, Any]] = {}

    for apk_path in apks:
        print(f"Scanning {apk_path.name}...")
        env = UnityPy.load(str(apk_path))
        for obj in env.objects:
            tname = obj.type.name
            if tname == "TextAsset":
                try:
                    data = obj.read()
                    name = getattr(data, "m_Name", "") or ""
                    if name:
                        text_assets.append(f"{apk_path.name}:{name}")
                except Exception:
                    pass
            elif tname == "MonoBehaviour":
                monobehaviour_count += 1
            elif tname in ("Sprite", "Texture2D"):
                if tname == "Sprite":
                    sprites_seen += 1
                else:
                    tex2d_seen += 1
                try:
                    data = obj.read()
                    name = getattr(data, "m_Name", "") or ""
                    if not name:
                        continue
                    nk = _norm_key(name)
                    # Strip common Unity sprite prefixes/suffixes
                    nk_clean = re.sub(r"^(item|bag|relic|boon|icon|spr)+", "", nk)
                    item_id = exact_map.get(nk) or exact_map.get(nk_clean)
                    if not item_id:
                        continue
                    # Prefer Sprite over Texture2D (Sprite is already atlas-cropped!)
                    if item_id in matched and matched[item_id]["kind"] == "Sprite" and tname == "Texture2D":
                        continue
                    img = data.image
                    cropped = _tight_crop_rgba(img)
                    if cropped is None:
                        continue
                    w, h = cropped.size
                    if w < 16 or h < 16:
                        continue
                    out_png = OUT_DIR / f"{item_id}.png"
                    cropped.save(out_png)
                    matched[item_id] = {
                        "item_id": item_id,
                        "asset_name": name,
                        "kind": tname,
                        "apk": apk_path.name,
                        "w": w,
                        "h": h,
                        "path": str(out_png),
                    }
                except Exception:
                    continue

    # Check how many of the 101 previously zero-sprite items are now covered
    existing_dirs = [
        Path(r"C:\Users\nicol\GitHub\backpack-brawl-bot\assets\templates\items_wikigg"),
        Path(r"C:\Users\nicol\GitHub\backpack-brawl-bot\assets\templates\items_catalog"),
        Path(r"C:\Users\nicol\GitHub\backpack-brawl-bot\assets\templates\items_wiki"),
        Path(r"C:\Users\nicol\GitHub\backpack-brawl-bot\assets\templates\items_live"),
        Path(r"C:\Users\nicol\GitHub\backpack-brawl-bot\assets\templates\items"),
    ]
    existing_ids: set[str] = set()
    for d in existing_dirs:
        if d.exists():
            for p in d.glob("*.png"):
                existing_ids.add(p.stem)
    missing_before = set(cat.items.keys()) - existing_ids
    newly_covered = missing_before & set(matched.keys())

    manifest = {
        "total_catalog_items": len(cat.items),
        "apk_matched_sprites": len(matched),
        "previously_missing_count": len(missing_before),
        "newly_covered_missing_count": len(newly_covered),
        "sprites_seen": sprites_seen,
        "tex2d_seen": tex2d_seen,
        "monobehaviour_count": monobehaviour_count,
        "text_assets_sample": text_assets[:40],
        "items": matched,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "items"}, indent=2))


if __name__ == "__main__":
    main()
