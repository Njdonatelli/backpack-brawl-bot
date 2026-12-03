"""Ronan-specific shop, stamina, bag, and Boon scoring strategy."""

from __future__ import annotations

from typing import TYPE_CHECKING

from backpack_brawl_bot.solver.hero_policy import RONAN_POLICY
from backpack_brawl_bot.solver.synergy import (
    detect_build_arc,
    evaluate_stamina_curve,
    score_arc_and_wiki_synergy,
    score_craft_path,
)
from backpack_brawl_bot.vision.tooltip import ItemTooltip

if TYPE_CHECKING:
    from backpack_brawl_bot.models.catalog import Catalog

# Single source of truth in `hero_policy.RONAN_POLICY` (re-exported for callers/tests).
_TIER_S = RONAN_POLICY.tier_s
_TIER_A = RONAN_POLICY.tier_a
_AVOID_ALWAYS = RONAN_POLICY.avoid_always
_AVOID_LATE = RONAN_POLICY.avoid_late
_JUNK_ITEMS = RONAN_POLICY.junk_shop_words

_RARITY_BONUS = {
    "mythic": 14.0,
    "legendary": 11.0,
    "epic": 8.0,
    "rare": 5.0,
    "uncommon": 2.0,
    "common": 0.0,
}

_BOON_KEYWORDS: dict[str, float] = {
    "heistmas": 8.0,
    "sticky fingers": 6.5,
    "thorn": 5.0,
    "armor": 4.5,
    "block": 4.5,
    "shield": 4.5,
    "stamina": 5.0,
    "weapon": 4.0,
    "melee": 4.0,
    "crit": 3.5,
    "health": 2.5,
    "regen": 3.0,
    "gold": 3.0,
    "haste": 3.5,
    "speed": 3.5,
    "bleed": 3.0,
    "folded steel": 5.0,
    "endurance": 4.5,
    "fortitude": 1.0,
    "bargain": 3.5,
    "stocking": 3.0,
    "wrap it up": -3.0,
    "thoughtful thrift": -3.0,
    "gambler": -2.5,
    "boulder": -5.0,
    "rock": -5.0,
    "snowball": -5.0,
}


def score_ronan_offer(
    tooltip: ItemTooltip | None,
    item_id: str | None,
    cost: int,
    on_sale: bool,
    round_num: int,
    unlocked_cells: int,
    weapons_count: int,
    empty_cells: int,
    *,
    board_item_ids: list[str] | set[str] | None = None,
    catalog: Catalog | None = None,
    hero_stamina_regen: float = 1.05,
    target_bag_cells: int = 38,
    bag_priority_until_round: int = 8,
    max_stamina_ratio: float = 1.25,
    stamina_overdraft_penalty: float = 8.0,
    gold: int = 12,
) -> tuple[float, str]:
    """Score a shop offer for Ronan using bag/stamina guards, wiki synergy, and craft paths."""
    label = (tooltip.name if tooltip is not None else None) or item_id or "unknown"
    low = label.lower()
    if any(ord(ch) > 127 for ch in label):
        return -25.0, f"{label} ({cost}g): hard_reject_non_ascii(-25)"
    is_bag = (
        tooltip.is_bag
        if tooltip is not None
        else any(k in low for k in ("bag", "pack", "sack", "pouch", "satchel", "quiver"))
    )
    category = tooltip.category if tooltip is not None else ("bag" if is_bag else "accessory")
    rarity = tooltip.rarity if tooltip is not None else "common"
    stamina_cost = 0.0 if "dagger" in low else (tooltip.stamina_cost if tooltip is not None else 0.0)
    has_craft = tooltip.has_craft if tooltip is not None else False

    score = 2.0
    reasons: list[str] = []

    if is_bag:
        # Keep expanding bags up to 46+ cells (and up to 52 when cramped) so Storage items never
        # stay stranded for lack of unlocked board space.
        soft_bag_cap = max(36, target_bag_cells - 4)
        if (
            unlocked_cells >= target_bag_cells
            or (round_num >= bag_priority_until_round and unlocked_cells >= 46 and empty_cells >= 4)
            or (unlocked_cells >= soft_bag_cap and unlocked_cells >= 46 and empty_cells >= 8)
        ):
            return -15.0, f"{label} ({cost}g): enough_bag_space(-15)"
        bag_bonus = 28.0 if (empty_cells < 6 or unlocked_cells < 44) else 16.0
        score += bag_bonus
        reasons.append(f"bag_expansion(+{bag_bonus:.0f})")

    in_tier_s = any(k in low for k in _TIER_S)
    in_tier_a = any(k in low for k in _TIER_A)
    if in_tier_s:
        score += 10.0
        reasons.append("tier_s(+10)")
    elif in_tier_a:
        score += 6.0
        reasons.append("tier_a(+6)")

    if any(k in low for k in _AVOID_ALWAYS):
        return -25.0, f"{label} ({cost}g): hard_reject_off_class(-25)"
    is_off_class = round_num >= 3 and any(k in low for k in _AVOID_LATE)
    if is_off_class:
        score -= 12.0
        reasons.append("off_class(-12)")
    is_junk = any(k in low for k in _JUNK_ITEMS)
    if is_junk:
        return -20.0, f"{label} ({cost}g): hard_reject_junk(-20)"

    is_stamina_weapon = category == "weapon" and not is_off_class and stamina_cost > 0.0
    is_shield_item = any(k in low for k in ("shield", "buckler", "aegis", "unbreakable"))
    if (
        round_num >= 4
        and rarity == "common"
        and not is_bag
        and not in_tier_s
        and not is_shield_item
        and not (is_stamina_weapon and weapons_count < 2)
    ):
        score -= 10.0
        reasons.append("late_common_filler(-10)")

    if empty_cells >= 4 and not is_off_class and not is_junk and not is_bag:
        score += 3.5
        reasons.append("fill_board(+3.5)")

    r_bonus = _RARITY_BONUS.get(rarity, 0.0)
    if r_bonus > 0:
        score += r_bonus
        reasons.append(f"{rarity}(+{r_bonus:.0f})")

    if on_sale:
        score += 4.5
        reasons.append("sale(+4.5)")
    if has_craft:
        score += 10.0
        reasons.append("craft(+10)")
    # Health potions trigger too late behind Ronan's heavy Armor wall.
    if any(k in low for k in ("health potion", "healing potion")):
        score -= 6.0
        reasons.append("ronan_hp_pot_late(-6)")
    # Late-game pure economy items cannot pay back their gold + board space past R5.
    if round_num >= 6 and any(k in low for k in ("treasure chest", "piggybank", "golden egg")):
        return -18.0, f"{label} ({cost}g): late_econ_trap(-18)"
    # Stop buying single Cactus / Tusk / Water Potion clutter past R5 once early crafts are done.
    if round_num >= 6 and (
        (any(k in low for k in ("cactus", "tusk")) and "cactrio" not in low)
        or "water potion" in low
    ):
        score -= 16.0
        reasons.append("late_small_craft_clutter(-16)")
    # Hard-reject low-tier stamina-hog starter weapons past R5 (and penalize duplicates at R3+ when wpn>=2).
    if any(
        k in low for k in ("training blade", "wooden sword", "wooden club", "broom", "throwing hatchet")
    ):
        if round_num >= 6:
            return -20.0, f"{label} ({cost}g): hard_reject_late_starter_weapon(-20)"
        if round_num >= 3 and weapons_count >= 2:
            score -= 20.0
            reasons.append("late_starter_weapon(-20)")
    if round_num >= 8 and rarity == "common" and "dagger" in low:
        return -20.0, f"{label} ({cost}g): hard_reject_late_common_dagger(-20)"

    # Stamina-sustain-aware weapon cap: count ONLY true stamina-generating items (never boots!),
    # capping at 2 stamina weapons without Banana/sustain, 3 with 1 sustain, 4 with >=2 sustain.
    sustain_count = (
        sum(
            1
            for bid in board_item_ids
            if any(
                sk in bid.lower()
                for sk in (
                    "banana",
                    "stamina",
                    "tenacity",
                    "wrath_potion",
                    "eggnog",
                    "heavenly_skull",
                )
            )
        )
        if board_item_ids is not None
        else 0
    )
    weapon_cap = 2 if (round_num <= 4 or (board_item_ids is not None and sustain_count == 0)) else (3 if sustain_count <= 1 else 4)
    carry_cap = 2 if (round_num <= 4 or (board_item_ids is not None and sustain_count == 0)) else (3 if sustain_count <= 1 else 4)
    _ronan_carry_names = (
        "fanged axe",
        "jagged blade",
        "hooked blade",
        "fanged blade",
        "iron sword",
        "fine sword",
        "hero sword",
        "excalibur",
        "rhongomiant",
        "errant lance",
        "tournament lance",
        "twinblade",
        "twinmaw",
        "bloodletter",
        "abraxas",
        "knight's razor",
        "champion's ripper",
        "double axe",
        "battle axe",
        "great axe",
        "wing clipper",
        "wingclipper",
        "soulstealer",
        "frost cleaver",
        "polyphemus' bane",
        "polyphemus bane",
        "sunforged",
        "frostbite",
        "celestial",
    )
    is_high_tier = rarity in ("rare", "epic", "legendary", "mythic") or in_tier_s
    is_carry_weapon = (
        category == "weapon"
        and not is_off_class
        and not is_junk
        and (stamina_cost > 0.0 or any(k in low for k in _ronan_carry_names))
        and (
            rarity in ("epic", "legendary", "mythic")
            or any(k in low for k in _ronan_carry_names)
        )
    )
    has_carry_weapon = bool(
        board_item_ids
        and any(
            any(
                ck in bid.lower().replace("_", " ")
                for ck in (
                    "fanged axe",
                    "jagged blade",
                    "hooked blade",
                    "fanged blade",
                    "iron sword",
                    "fine sword",
                    "hero sword",
                    "excalibur",
                    "rhongomiant",
                    "errant lance",
                    "tournament lance",
                    "twinblade",
                    "twinmaw",
                    "bloodletter",
                    "abraxas",
                    "knight s razor",
                    "champion s ripper",
                    "double axe",
                    "battle axe",
                    "great axe",
                    "wing clipper",
                    "wingclipper",
                )
            )
            for bid in board_item_ids
        )
    )
    has_starter_weapon = bool(
        board_item_ids
        and any(
            any(
                sw in bid.lower()
                for sw in (
                    "wooden_sword",
                    "training_blade",
                    "broom",
                    "torch",
                    "wooden_club",
                )
            )
            for bid in board_item_ids
        )
    )
    is_endgame_carry = is_carry_weapon and rarity in ("epic", "legendary", "mythic")
    needs_carry_upgrade = is_carry_weapon and round_num >= 4 and not has_carry_weapon and weapons_count <= carry_cap
    wants_endgame_swap = (
        is_carry_weapon
        and (
            (is_endgame_carry and round_num >= 8)
            or (rarity in ("rare", "epic", "legendary", "mythic") and round_num >= 5 and has_starter_weapon)
        )
        and (weapons_count < carry_cap or (has_starter_weapon and weapons_count <= weapon_cap))
    )
    if is_stamina_weapon and weapons_count < 2:
        score += 26.0
        reasons.append("need_stamina_weapon(+26)")
        if is_carry_weapon:
            score += 12.0
            reasons.append("early_carry_weapon(+12)")
    elif needs_carry_upgrade:
        score += 24.0
        reasons.append("upgrade_to_carry_weapon(+24)")
    elif wants_endgame_swap:
        score += 24.0
        reasons.append("upgrade_endgame_carry(+24)")
    elif is_carry_weapon and weapons_count < carry_cap or is_stamina_weapon and is_high_tier and weapons_count < weapon_cap:
        score += 20.0
        reasons.append("high_tier_weapon(+20)")
    elif is_stamina_weapon and weapons_count < weapon_cap and round_num >= 4:
        score += 10.0
        reasons.append("scale_weapon(+10)")
    elif category == "weapon" and stamina_cost == 0.0 and weapons_count < 4 and not is_off_class:
        score += 10.0
        reasons.append("free_dps_weapon(+10)")
    elif category == "weapon" and stamina_cost > 0:
        if weapons_count >= weapon_cap:
            return (
                -16.0,
                f"{label} ({cost}g): stamina_cap({weapons_count}/{weapon_cap},-16)",
            )
    elif not is_bag and stamina_cost == 0.0 and weapons_count >= 2:
        score += 3.0
        reasons.append("zero_stam_synergy(+3)")

    if is_carry_weapon and round_num >= 3 and weapons_count < 2:
        score += 15.0
        reasons.append("starved_for_carry_weapon(+15)")
    if is_carry_weapon and round_num >= 6 and (
        weapons_count < carry_cap or not has_carry_weapon or wants_endgame_swap
    ):
        score += 18.0
        reasons.append("late_carry_weapon(+18)")

    shield_count = (
        sum(
            1
            for bid in board_item_ids
            if any(sk in bid.lower() for sk in ("shield", "buckler", "aegis", "unbreakable"))
        )
        if board_item_ids is not None
        else 0
    )
    if round_num >= 2 and not is_off_class and is_shield_item:
        completes_unbreakable = bool(
            board_item_ids
            and (
                ("knight's aegis" in low and any("defender" in b.lower() for b in board_item_ids))
                or ("defender's shield" in low and any("aegis" in b.lower() for b in board_item_ids))
            )
        )
        if shield_count == 0:
            score += 26.0
            reasons.append("ronan_shield(+26)")
        elif shield_count == 1 or "unbreakable" in low or completes_unbreakable:
            score += 14.0
            reasons.append("ronan_shield(+14)")
        else:
            # Hard-cap at 2 Shields so 3-4 huge 2x2 Shields never starve Ronan's carry weapon space.
            return -12.0, f"{label} ({cost}g): enough_shields(-12)"
    elif (
        round_num >= 3
        and not is_off_class
        and (category == "armor" or any(k in low for k in ("plate", "chainmail", "scalemail", "armor", "helmet")))
        and "armor kit" not in low
    ):
        is_chest_piece = any(
            k in low for k in ("platemail", "plate armor", "scalemail", "chainmail", "leather armor", "thornwall")
        )
        has_chest_armor = bool(
            board_item_ids
            and any(
                any(ak in bid.lower() for ak in ("armor", "platemail", "scalemail", "chainmail", "thornwall"))
                and "armor_kit" not in bid.lower()
                for bid in board_item_ids
            )
        )
        if is_chest_piece:
            armor_bonus = 16.0 if (round_num >= 5 and not has_chest_armor) else 10.0
        else:
            # Cap Boots / Helmets bonus so duplicate 2x2 boots never outbid Carry Weapons or Shields.
            armor_bonus = 4.0
        score += armor_bonus
        reasons.append(f"ronan_armor(+{armor_bonus:.0f})")

    if "amethyst pendant" in low:
        has_fine_sword = bool(
            board_item_ids
            and any("fine_sword" in bid.lower() or "fine sword" in bid.lower() for bid in board_item_ids)
        )
        if not has_fine_sword:
            return -14.0, f"{label} ({cost}g): orphan_amethyst_pendant(-14)"

    if "armor kit" in low:
        if board_item_ids is not None:
            has_kit_already = any("armor_kit" in bid.lower() or "armor kit" in bid.lower() for bid in board_item_ids)
            has_armor_kit_partner = any(
                any(
                    pk in bid.lower()
                    for pk in ("armor", "platemail", "scalemail", "chainmail", "thornwall", "skull_cap", "leather_belt")
                )
                and "armor_kit" not in bid.lower()
                for bid in board_item_ids
            )
            if not has_armor_kit_partner or has_kit_already:
                return -16.0, f"{label} ({cost}g): orphan_armor_kit(-16)"
        else:
            return -16.0, f"{label} ({cost}g): orphan_armor_kit(-16)"

    # Forge bars (Iron Bar / Steel Bar) are Ronan's core Tier-3/4/5 upgrade engine:
    # Jagged Blade + Iron Bar -> Champion's Ripper -> Excalibur; Wooden Sword + Iron Bar -> Knight's Razor;
    # Leather Armor + Iron Bar -> Chainmail; Heater Shield + Iron Bar -> Reinforced Shield.
    if any(bk in low for bk in ("iron bar", "tron bar", "steel bar")):
        if board_item_ids is not None:
            has_bar_already = any(
                any(bk in bid.lower().replace("_", " ") for bk in ("iron bar", "steel bar"))
                for bid in board_item_ids
            )
            has_forge_partner = any(
                any(
                    fp in bid.lower().replace("_", " ")
                    for fp in (
                        "jagged blade",
                        "wooden sword",
                        "iron sword",
                        "fine sword",
                        "leather armor",
                        "chainmail",
                        "heater shield",
                        "leather cap",
                    )
                )
                for bid in board_item_ids
            )
            if has_forge_partner and not has_bar_already:
                score += 24.0
                reasons.append("forge_upgrade_bar(+24)")
            else:
                return -16.0, f"{label} ({cost}g): orphan_forge_bar(-16)"
        else:
            return -16.0, f"{label} ({cost}g): orphan_forge_bar(-16)"

    if "whetstone" in low and board_item_ids is not None:
        has_whet_partner = any(
            any(
                wp in bid.lower().replace("_", " ")
                for wp in ("training blade", "iron sword", "wooden sword", "fine sword", "gleaming kunai")
            )
            for bid in board_item_ids
        )
        if has_whet_partner:
            score += 18.0
            reasons.append("forge_whetstone_upgrade(+18)")

    if (
        ("knight's sigil" in low or "knights sigil" in low)
        and board_item_ids is not None
        and any(
            any(
                sp in bid.lower().replace("_", " ")
                for sp in ("champion", "ripper", "errant lance", "jagged blade")
            )
            for bid in board_item_ids
        )
    ):
        score += 22.0
        reasons.append("mythic_sigil_craft(+22)")

    if (
        weapons_count >= 1
        and not is_bag
        and any(
            k in low
            for k in (
                "banana",
                "stamina",
                "tenacity",
                "wrath potion",
                "heavenly skull",
                "golden eggnog",
            )
        )
    ):
        stam_boost = (
            30.0
            if (sustain_count == 0 and (weapons_count >= 2 or round_num >= 4))
            else (
                24.0
                if (weapons_count >= 2 and sustain_count < 2)
                else (16.0 if (weapons_count >= 1 and sustain_count == 0) else 10.0)
            )
        )
        score += stam_boost
        reasons.append(f"stamina_sustain(+{stam_boost:.0f})")

    # Context-aware wiki synergy, dynamic stamina curve, and 391-recipe craft-path valuation.
    if board_item_ids is not None and not is_bag:
        resolved_key = item_id or low.replace(" ", "_").replace("'", "_")
        arc_summary = detect_build_arc(
            board_item_ids,
            catalog=catalog,
            hero_stamina_regen=hero_stamina_regen,
            round_num=round_num,
        )
        syn_delta, syn_reasons = score_arc_and_wiki_synergy(
            resolved_key, label, arc_summary, catalog=catalog
        )
        if syn_delta != 0.0:
            score += syn_delta
            reasons.extend(syn_reasons)

        cat_it = catalog.items.get(resolved_key) if catalog is not None else None
        eff_cd = float(cat_it.cooldown) if cat_it is not None and cat_it.cooldown > 0 else 2.2
        stam_delta, stam_reason = evaluate_stamina_curve(
            offer_stamina_cost=stamina_cost,
            offer_cooldown=eff_cd,
            offer_label=label,
            arc_summary=arc_summary,
            max_stamina_ratio=max_stamina_ratio,
            overdraft_penalty=stamina_overdraft_penalty,
            weapons_count=weapons_count,
        )
        cpath_delta = 0.0
        cpath_reason: str | None = None
        if catalog is not None:
            cpath = score_craft_path(
                resolved_key, set(board_item_ids), catalog, hero="ronan"
            )
            if cpath.score_delta > 0.0:
                cpath_delta = cpath.score_delta
                cpath_reason = cpath.reason

        # Hard stamina overdraft ceiling: never stack another non-merging stamina weapon once
        # projected stamina demand hits severe overdraft (stam_delta <= -8.0, ~1.8x supply) with <2 sustain.
        # Exceptions:
        # 1) Never hard-reject a Tier-S carry weapon replacing a disposable starter weapon (R<=5 or >=1 sustain).
        # 2) At R8+ with >=1 true stamina sustain (Banana/Stamina Sack) and <=3 weapons, never hard-reject
        #    a Legendary/Mythic carry weapon or a Rare/Epic+ upgrade over cheap early weapons (Fanged Axe / Jagged Blade),
        #    otherwise rich late-game Ronan boards lock at 2x Fanged Axe and lose to DPS deficit with 35g unspent.
        has_starter_wpn = bool(
            board_item_ids
            and (set(board_item_ids) & {"wooden_sword", "training_blade", "broadsword", "wooden_club"})
        )
        has_early_wpn = has_starter_wpn or bool(
            board_item_ids
            and (set(board_item_ids) & {"fanged_axe", "jagged_blade", "hooked_blade", "iron_sword"})
        )
        is_endgame_carry_upgrade = (
            is_carry_weapon
            and round_num >= 8
            and sustain_count >= 1
            and weapons_count <= 3
            and (
                rarity in ("legendary", "mythic")
                or (rarity in ("rare", "epic") and has_early_wpn and cost >= 6)
            )
        )
        if (
            is_stamina_weapon
            and stam_delta <= -8.0
            and stam_reason is not None
            and weapons_count >= 2
            and sustain_count < 2
            and cpath_delta < 15.0
            and not is_endgame_carry_upgrade
            and not (
                is_carry_weapon
                and has_starter_wpn
                and weapons_count <= 2
                and (sustain_count >= 1 or round_num <= 5)
            )
        ):
            return -14.0, f"{label} ({cost}g): stamina_overdraft({stam_reason})"

        # With 2+ true stamina sustain items (e.g. 2 Bananas / Stamina Potions), never suppress
        # carry weapons when at <=3 weapons.
        if (
            stam_delta != 0.0
            and stam_reason is not None
            and not (
                stam_delta < 0.0 and is_carry_weapon and sustain_count >= 2 and weapons_count <= 3
            )
        ):
            score += stam_delta
            reasons.append(stam_reason)

        if cpath_delta > 0.0 and cpath_reason is not None:
            score += cpath_delta
            reasons.append(cpath_reason)

    # Weapon-first discipline: when starved for weapons (<2 stamina weapons at R4+), suppress
    # low-impact filler accessories/extra cloaks/hats/boots/2nd shields so gold & board pockets stay open
    # for carry weapons — without ever starving Tier-S core armor/utility/sustain!
    is_essential_non_weapon = (
        is_bag
        or category == "weapon"
        or in_tier_s
        or (is_shield_item and shield_count == 0)
        or (sustain_count == 0 and "banana" in low)
        or any(
            fk in low
            for fk in (
                "iron bar",
                "steel bar",
                "whetstone",
                "knight's sigil",
                "platemail",
                "plate armor",
                "scalemail",
                "chainmail",
                "leather armor",
                "thornwall",
            )
        )
    )
    if round_num >= 4 and weapons_count < 2 and not is_essential_non_weapon:
        score -= 14.0
        reasons.append("need_weapons_first(-14)")

    if (
        gold >= 20
        and round_num >= 8
        and not is_bag
        and not is_off_class
        and not is_junk
        and empty_cells >= 2
        and rarity in ("rare", "epic", "legendary", "mythic")
        and (weapons_count >= 2 or category == "weapon" or (is_shield_item and shield_count == 0))
    ):
        score += 6.0
        reasons.append("rich_spend_upgrade(+6)")

    cost_weight = 0.35 if gold >= 24 else (0.55 if (gold >= 16 or round_num >= 10) else 0.9)
    net = score - float(cost) * cost_weight
    return net, f"{label} ({cost}g): " + (", ".join(reasons) if reasons else "base")


def score_ronan_boon(card_text: str) -> float:
    """Score a Boon card's OCR text for Ronan synergy."""
    low = card_text.lower()
    return sum(weight for kw, weight in _BOON_KEYWORDS.items() if kw in low)
