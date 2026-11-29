"""Enoch-specific shop, stamina, bag, and Boon scoring strategy."""

from __future__ import annotations

from backpack_brawl_bot.vision.tooltip import ItemTooltip

_ENOCH_TIER_S = (
    "bag of lost souls",
    "soulharvester",
    "duskreaver",
    "grim scythe",
    "simple sickle",
    "cat-o-lantern",
    "black cat",
    "scarecrow",
    "jack-o-lantern",
    "haunted bat",
    "all-seeing bat",
    "ancient soul",
    "flying broomstick",
    "cemetery sweeper",
    "bloodsucker",
    "rebirth mask",
    "bat visor",
    "unblinking overwatch",
    "trick-or-treat",
    "jelly jar",
    "candy swirl",
    "cursed candy",
    "harvest skull",
    "spiderweb",
    "lantern",
    "graveyard soil",
    "eyeball",
    "spiked shield",
    "tower shield",
    "knight's shield",
    "plate armor",
    "chainmail",
    "leather armor",
    "wooden buckler",
    "whetstone",
    "cactus",
)

_ENOCH_TIER_A = (
    "harvest pumpkin",
    "pumpkin patch",
    "shield",
    "buckler",
    "armor",
    "helm",
    "clover",
    "banana",
    "apple",
    "stamina potion",
    "health potion",
    "mana potion",
    "heroic potion",
    "dagger",
    "sword",
    "axe",
    "spear",
    "bow",
    "ruby",
    "emerald",
    "sapphire",
    "topaz",
    "amethyst",
    "boots",
    "gloves",
    "ring",
    "amulet",
    "herb",
    "skull",
    "candy",
    "bat",
    "scythe",
    "soul",
)

_ENOCH_JUNK = ("rock", "pebble", "coal", "fisherman", "hook", "wooden stick")

_RARITY_BONUS = {
    "mythic": 15.0,
    "legendary": 12.0,
    "epic": 8.5,
    "rare": 5.0,
    "uncommon": 2.0,
    "common": 0.0,
}

_ENOCH_BOON_KEYWORDS: dict[str, float] = {
    "curse": 5.5,
    "blind": 5.0,
    "soul": 5.0,
    "regen": 4.5,
    "lifesteal": 5.0,
    "vampir": 5.0,
    "armor": 4.5,
    "health": 4.0,
    "pumpkin": 4.5,
    "treat": 4.0,
    "candy": 4.0,
    "haste": 4.0,
    "speed": 4.0,
    "stamina": 4.0,
    "gold": 3.5,
    "thorn": 3.5,
    "poison": 3.5,
    "crit": 3.0,
}


def score_enoch_offer(
    tooltip: ItemTooltip | None,
    item_id: str | None,
    cost: int,
    on_sale: bool,
    round_num: int,
    unlocked_cells: int,
    weapons_count: int,
    empty_cells: int,
) -> tuple[float, str]:
    """Score a shop offer for Enoch (bags, zero-stamina class items, stamina guardrail)."""
    label = (tooltip.name if tooltip is not None else None) or item_id or "unknown"
    low = label.lower()
    is_bag = tooltip.is_bag if tooltip is not None else ("bag" in low or "pack" in low or "belt" in low)
    category = tooltip.category if tooltip is not None else ("bag" if is_bag else "accessory")
    rarity = tooltip.rarity if tooltip is not None else "common"
    stamina_cost = tooltip.stamina_cost if tooltip is not None else 0.0
    has_craft = tooltip.has_craft if tooltip is not None else False

    score = 2.5
    reasons: list[str] = []

    if is_bag and unlocked_cells < 28:
        score += 24.0
        reasons.append("bag_expansion(+24)")

    in_tier_s = any(k in low for k in _ENOCH_TIER_S)
    in_tier_a = any(k in low for k in _ENOCH_TIER_A)
    if in_tier_s:
        score += 15.0
        reasons.append("enoch_s(+15)")
    elif in_tier_a:
        score += 7.5
        reasons.append("enoch_a(+7.5)")

    is_junk = any(k in low for k in _ENOCH_JUNK) or (
        round_num > 4 and "broom" in low and "flying" not in low
    )
    if is_junk:
        score -= 8.0
        reasons.append("junk(-8)")
    elif not is_bag and not in_tier_s and not in_tier_a and rarity in ("common", "uncommon"):
        # Heroic discipline: do not waste gold/cells on off-class common filler (rats, bugs, carp).
        score -= 5.0
        reasons.append("off_class_filler(-5)")

    r_bonus = _RARITY_BONUS.get(rarity, 0.0)
    if r_bonus > 0:
        score += r_bonus
        reasons.append(f"{rarity}(+{r_bonus:.0f})")

    if on_sale:
        score += 4.0
        reasons.append("sale(+4)")
    if has_craft:
        score += 3.5
        reasons.append("craft(+3.5)")

    # Enoch has 6.0 stamina (1.15/s): strongly prioritize getting 2-3 weapons first!
    weapon_cap = 2 if round_num <= 5 else 3
    if category == "weapon":
        if weapons_count < 2:
            score += 14.0
            reasons.append("need_weapons(+14)")
        elif stamina_cost > 0 and weapons_count >= weapon_cap:
            score -= 12.0
            reasons.append(f"stamina_cap({weapons_count}/{weapon_cap},-12)")
    elif not is_bag and stamina_cost == 0.0:
        if "harvest pumpkin" in low and round_num >= 3:
            score -= 2.0
            reasons.append("cap_pumpkins(-2)")
        else:
            score += 3.5
            reasons.append("zero_stam(+3.5)")

    net = score - float(cost) * 0.85
    return net, f"{label} ({cost}g): " + (", ".join(reasons) if reasons else "base")


def score_enoch_boon(card_text: str) -> float:
    """Score a Boon card's OCR text for Enoch synergy."""
    low = card_text.lower()
    return sum(weight for kw, weight in _ENOCH_BOON_KEYWORDS.items() if kw in low)
