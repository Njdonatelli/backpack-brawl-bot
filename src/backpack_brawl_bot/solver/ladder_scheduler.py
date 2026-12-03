"""Quest-aware & ranked-ladder hero scheduler for maximizing daily revenue + ELO climb."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from backpack_brawl_bot.automation.revenue_ledger import ActiveQuest

# Hero mechanic affinities for rapidly clearing Daily & Weekly Quests while climbing Ranked.
_HERO_QUEST_AFFINITIES: dict[str, tuple[str, ...]] = {
    "ronan": ("armor", "block", "thorns", "bleed", "cleanse", "melee", "weapon", "shield", "crit", "ronan"),
    "enoch": ("curse", "regen", "health", "heal", "poison", "blind", "soul", "food", "enoch"),
    "chana": ("burn", "mana", "chill", "frost", "fire", "magic", "wand", "staff", "chana"),
    "nymphedora": ("haste", "crit", "luck", "bow", "arrow", "speed", "dodge", "nymphedora"),
    "sage": ("poison", "bleed", "bolt", "crossbow", "crit", "debuff", "sage"),
    "buzz": ("poison", "bee", "pet", "thorns", "haste", "regen", "buzz"),
    "harkon": ("empower", "weapon", "melee", "lifesteal", "damage", "crit", "harkon"),
    "tink": ("armor", "burn", "crit", "gadget", "tool", "bomb", "tink"),
    "dorf": ("armor", "gold", "ore", "gem", "burn", "weapon", "dorf"),
    "skara": ("bleed", "empower", "weapon", "damage", "haste", "skara"),
    "celeste": ("static", "haste", "cleanse", "mana", "crit", "celeste"),
    "morrow": ("insanity", "fish", "pet", "tentacle", "curse", "morrow"),
}

# Tuned bot policy maturity bonus (Ronan & Enoch have dedicated live strategies).
_BOT_POLICY_MATURITY: dict[str, float] = {
    "ronan": 25.0,
    "enoch": 14.0,
}


@dataclass(frozen=True)
class HeroLadderRecommendation:
    """Ranked recommendation balancing ladder climb strength and quest revenue."""

    hero: str
    rating: int
    level: int
    score: float
    matched_quests: tuple[str, ...]
    reason: str


def load_owned_heroes(path: Path) -> list[dict]:
    """Load owned heroes from `data/unlocked_heroes.json`."""
    if not path.exists():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [r for r in rows if isinstance(r, dict) and r.get("owned", True)]


def recommend_ladder_hero(
    owned_heroes: list[dict],
    active_quests: list[ActiveQuest] | None = None,
    *,
    preferred_hero: str | None = None,
    prioritize_quests: bool = True,
) -> list[HeroLadderRecommendation]:
    """Rank owned heroes by combined Ranked ladder win-rate strength + active quest revenue."""
    quests = [q for q in (active_quests or []) if not q.is_complete]
    recs: list[HeroLadderRecommendation] = []

    if not owned_heroes:
        fallback = (preferred_hero or "ronan").strip().lower()
        return [
            HeroLadderRecommendation(
                hero=fallback,
                rating=0,
                level=1,
                score=100.0,
                matched_quests=(),
                reason="fallback_default",
            )
        ]

    for row in owned_heroes:
        name = str(row.get("name", "")).strip().lower()
        if not name:
            continue
        rating = int(row.get("rating", 0) or 0)
        level = int(row.get("level", 1) or 1)
        affinities = _HERO_QUEST_AFFINITIES.get(name, (name,))
        matched: list[str] = []
        quest_bonus = 0.0
        for q in quests:
            low_obj = q.objective.lower()
            if any(kw in low_obj for kw in affinities):
                matched.append(q.title or q.objective[:32])
                quest_bonus += 12.0 + min(12.0, q.xp_reward / 50.0)

        maturity = _BOT_POLICY_MATURITY.get(name, 4.0)
        # Higher hero level = stronger starting stats & win-rate for Bronze/Silver/Gold Victory Chests;
        # lower rating heroes climb faster per win for Milestone & Trophy Scroll chests.
        climb_value = min(15.0, level * 0.8) + max(0.0, (450 - rating) * 0.02)
        pref_bonus = 10.0 if (preferred_hero and name == preferred_hero.strip().lower()) else 0.0
        total = maturity + climb_value + pref_bonus + (quest_bonus if prioritize_quests else quest_bonus * 0.25)

        parts = [f"policy({maturity:.0f})", f"lvl{level}_elo{rating}"]
        if matched:
            parts.append(f"quests({len(matched)},+{quest_bonus:.0f})")
        if pref_bonus > 0:
            parts.append("preferred(+10)")
        recs.append(
            HeroLadderRecommendation(
                hero=name,
                rating=rating,
                level=level,
                score=round(total, 2),
                matched_quests=tuple(matched),
                reason=", ".join(parts),
            )
        )

    recs.sort(key=lambda r: r.score, reverse=True)
    return recs
