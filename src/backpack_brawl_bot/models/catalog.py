"""Catalog loader for items and crafting recipes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from backpack_brawl_bot.models.schemas import ItemDef, RecipeDef


@dataclass(frozen=True)
class Catalog:
    """In-memory lookup catalog for items and recipes."""

    items: dict[str, ItemDef]
    recipes: dict[str, RecipeDef]
    starter_seed: bool = True
    multi_recipes: tuple[tuple[tuple[str, ...], str], ...] = ()

    def get_item(self, item_id: str) -> ItemDef:
        """Return an ItemDef by ID or raise KeyError."""
        return self.items[item_id]

    def get_recipe(self, recipe_id: str) -> RecipeDef:
        """Return a RecipeDef by ID or raise KeyError."""
        return self.recipes[recipe_id]

    def for_hero(self, hero: str) -> Catalog:
        """Return a hero-scoped view keeping only `hero`-exclusive and `Shared` items/recipes."""
        target = hero.strip().lower()
        if not target or target == "shared":
            return self
        scoped_items = {
            iid: item
            for iid, item in self.items.items()
            if (item.hero or "shared").strip().lower() in ("shared", "", target)
        }
        scoped_recipes = {
            rid: rec
            for rid, rec in self.recipes.items()
            if rec.ingredients[0] in scoped_items
            and rec.ingredients[1] in scoped_items
            and (rec.result_id in scoped_items or rec.result_id not in self.items)
        }
        scoped_multi = tuple(
            (ings, res)
            for ings, res in self.multi_recipes
            if all(ing in scoped_items for ing in ings)
            and (res in scoped_items or res not in self.items)
        )
        return Catalog(
            items=scoped_items,
            recipes=scoped_recipes,
            starter_seed=self.starter_seed,
            multi_recipes=scoped_multi,
        )


def load_catalog(
    items_path: Path | None = None,
    recipes_path: Path | None = None,
    include_unlocked: bool = False,
) -> Catalog:
    """Load starter items and recipes from JSON files, optionally merging unlocked items."""
    if include_unlocked:
        from backpack_brawl_bot.models.catalog_builder import load_full_catalog

        return load_full_catalog(items_path=items_path, recipes_path=recipes_path)

    repo_root = Path(__file__).resolve().parents[3]
    resolved_items = items_path or (repo_root / "data" / "items_starter.json")
    resolved_recipes = recipes_path or (repo_root / "data" / "recipes_starter.json")

    items_raw = json.loads(resolved_items.read_text(encoding="utf-8"))
    recipes_raw = json.loads(resolved_recipes.read_text(encoding="utf-8"))

    items = {
        entry["id"]: ItemDef.model_validate(entry)
        for entry in items_raw["items"]
    }
    recipes = {
        entry["id"]: RecipeDef.model_validate(entry)
        for entry in recipes_raw["recipes"]
    }
    starter_seed = bool(
        items_raw.get("starter_seed", False) or recipes_raw.get("starter_seed", False)
    )
    return Catalog(items=items, recipes=recipes, starter_seed=starter_seed)
