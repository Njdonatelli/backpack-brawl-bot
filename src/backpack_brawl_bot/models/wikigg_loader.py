"""Typed loaders for backpackbrawl.wiki.gg ingested JSON datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def _default_data_dir() -> Path:
    """Return the repository `data/` directory."""
    return Path(__file__).resolve().parents[3] / "data"


class WikiAbility(BaseModel):
    """Single triggered ability entry parsed from a wiki.gg item or boon page."""

    model_config = ConfigDict(frozen=True)

    trigger: str | None = None
    effects: tuple[str, ...] = ()


class WikiRecipe(BaseModel):
    """Deduplicated crafting recipe from `data/wikigg_recipes.json`."""

    model_config = ConfigDict(frozen=True)

    id: str
    result_id: str
    result_name: str
    ingredients: tuple[str, ...]
    ingredient_names: tuple[str, ...] = ()


class WikiItem(BaseModel):
    """Normalized item record from `data/wikigg_items.json`."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    page_title: str = ""
    hero: str = "Shared"
    rarity: str = "Common"
    types: tuple[str, ...] = ()
    cost: int = 0
    unlock_source: str = ""
    purchasable: bool = False
    damage_min: float | None = None
    damage_max: float | None = None
    cooldown: float | None = None
    accuracy: float | None = None
    stamina_cost: float | None = None
    crit_chance: float | None = None
    crit_damage: float | None = None
    cells: tuple[tuple[int, int], ...] = ()
    stars: tuple[tuple[int, int], ...] = ()
    abilities: tuple[WikiAbility, ...] = ()
    level_up_trigger: str | None = None
    level_up_effect: str | None = None
    recipes: tuple[WikiRecipe, ...] = ()
    revision_timestamp: str | None = None


class WikiHeroSkin(BaseModel):
    """Hero skin entry from `{{Infobox Hero}}`."""

    model_config = ConfigDict(frozen=True)

    name: str
    image: str | None = None


class WikiHeroLore(BaseModel):
    """Hero tagline and lore description."""

    model_config = ConfigDict(frozen=True)

    tagline: str | None = None
    description: str | None = None


class WikiHeroRankUnlocks(BaseModel):
    """Rank-tier unlock summaries for a hero."""

    model_config = ConfigDict(frozen=True)

    silver: str | None = None
    gold: str | None = None
    emerald: str | None = None


class WikiHero(BaseModel):
    """Playable hero metadata from `data/wikigg_heroes.json`."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    wiki_page_exists: bool = True
    revision_timestamp: str | None = None
    purchase_price: str | None = None
    release_date: str | None = None
    start_of_combat_stat: str | None = None
    start_of_combat_value: int | None = None
    skins: tuple[WikiHeroSkin, ...] = ()
    lore: WikiHeroLore = Field(default_factory=WikiHeroLore)
    level_unlocks: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    rank_unlocks: WikiHeroRankUnlocks = Field(default_factory=WikiHeroRankUnlocks)


class WikiSharedInfo(BaseModel):
    """Shared Items wiki section metadata."""

    model_config = ConfigDict(frozen=True)

    id: str = "shared"
    name: str = "Shared"
    wiki_title: str = "Shared Items"
    wiki_page_exists: bool = True
    revision_timestamp: str | None = None
    description: str | None = None


class WikiBoonLevelUp(BaseModel):
    """Boon level-up scaling entry."""

    model_config = ConfigDict(frozen=True)

    level: int | str | None = None
    trigger: str | None = None
    effect: str | None = None


class WikiBoon(BaseModel):
    """Boon definition from Cargo `Boon` table plus parsed wikitext abilities."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    max_level: int = 1
    type: str = ""
    seasons: tuple[str, ...] = ()
    table: str | None = None
    event_status: str | None = None
    revision_timestamp: str | None = None
    abilities: tuple[WikiAbility, ...] = ()
    level_up_abilities: tuple[WikiBoonLevelUp, ...] = ()


class WikiAbsorbEffect(BaseModel):
    """Absorb effect entry from Cargo `Absorb_Effects` table."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    rarity: str = ""
    types: tuple[str, ...] = ()
    hero: str = "Shared"
    unlock_source: str = ""
    effect: str = ""


class WikiHeistStep(BaseModel):
    """Single step within a Cargo `Heist` entry."""

    model_config = ConfigDict(frozen=True)

    step: int
    condition: str | None = None
    requires: tuple[str, ...] = ()
    num_reward: int | str | None = None
    rewards: tuple[str, ...] = ()


class WikiHeist(BaseModel):
    """Heist quest chain from Cargo `Heist` table."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    hero: str = "Shared"
    steps: tuple[WikiHeistStep, ...] = ()


class WikiHeroesBundle(BaseModel):
    """Full parsed payload of `data/wikigg_heroes.json`."""

    model_config = ConfigDict(frozen=True)

    metadata: dict[str, Any] = Field(default_factory=dict)
    heroes: dict[str, WikiHero] = Field(default_factory=dict)
    shared: WikiSharedInfo = Field(default_factory=WikiSharedInfo)
    boons: dict[str, WikiBoon] = Field(default_factory=dict)
    absorb_effects: dict[str, WikiAbsorbEffect] = Field(default_factory=dict)
    heists: dict[str, WikiHeist] = Field(default_factory=dict)


def load_wikigg_items(path: Path | None = None) -> dict[str, WikiItem]:
    """Load all wiki.gg items from `data/wikigg_items.json` keyed by item slug."""
    resolved = path or (_default_data_dir() / "wikigg_items.json")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    items_raw: dict[str, dict[str, Any]] = raw.get("items") or {}
    return {
        item_id: WikiItem.model_validate(entry)
        for item_id, entry in items_raw.items()
    }


def load_wikigg_recipes(path: Path | None = None) -> list[WikiRecipe]:
    """Load all deduplicated wiki.gg crafting recipes from `data/wikigg_recipes.json`."""
    resolved = path or (_default_data_dir() / "wikigg_recipes.json")
    raw: list[dict[str, Any]] = json.loads(resolved.read_text(encoding="utf-8"))
    return [WikiRecipe.model_validate(entry) for entry in raw]


def load_wikigg_heroes(path: Path | None = None) -> WikiHeroesBundle:
    """Load heroes, shared info, boons, absorb effects, and heists from `data/wikigg_heroes.json`."""
    resolved = path or (_default_data_dir() / "wikigg_heroes.json")
    raw: dict[str, Any] = json.loads(resolved.read_text(encoding="utf-8"))
    return WikiHeroesBundle.model_validate(raw)
