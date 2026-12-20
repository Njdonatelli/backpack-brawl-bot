"""Regression, boundary, and Tier-1 parity tests for the 2026-12-19 social (YouTube + TikTok) ingestion."""

from __future__ import annotations

from backpack_brawl_bot.models import load_full_catalog
from backpack_brawl_bot.solver import hero_policy, hero_strategy
from backpack_brawl_bot.solver.hero_policy import (
    ENOCH_POLICY,
    get_hero_policy,
    validate_hero_policy,
)
from backpack_brawl_bot.solver.hero_strategy import (
    _HERO_EXTRA_BOONS,
    _HERO_RELIC_UNIQUE_BONUSES,
    _HERO_YOUTUBE_TIER_S,
    _TRAP_RELIC_UNIQUE_PENALTIES,
    HERO_PROFILES,
    score_hero_boon,
    score_hero_offer,
    score_hero_relic_or_unique,
)
from backpack_brawl_bot.vision.tooltip import ItemTooltip

_NEW_TIER_S: dict[str, tuple[str, ...]] = {
    "pepper": ("charcuterie shield", "spirit biscuit", "ratomelon"),
    "nymphedora": ("stalker's shiv", "dragonfang"),
    "chana": ("book of everlasting flame", "mana strudel", "hungry wand"),
    "skara": (
        "main event maul",
        "champion's laurels",
        "blooddrinker",
        "crowdpleaser's crusher",
        "chained twin choppers",
        "performance potion",
    ),
    "buzz": (
        "starwing",
        "buzzing bungalow",
        "queen bee",
        "champion bee",
        "worker bee",
        "red widow",
        "brainsquasher",
        "stingtrap",
    ),
    "dorf": ("dark iron anvil", "crystal golem", "mining helmet"),
}


def test_sb01_enoch_policy_and_strategy_agree_on_banana_and_travelers_hat() -> None:
    """sp-01: Enoch shop, board and Storage agree: Banana is junk, Traveler's Hat is not Tier-A."""
    catalog = load_full_catalog()
    assert ENOCH_POLICY.is_junk_board("Banana") is True
    assert ENOCH_POLICY.is_junk_storage("Banana") is True
    assert ENOCH_POLICY.item_caps["banana"] == 0
    assert "traveler's hat" not in hero_policy._ENOCH_TIER_A
    assert "traveler's hat" not in hero_strategy._ENOCH_TIER_A
    assert "banana" in hero_policy._ENOCH_JUNK_WORDS
    assert "banana" in hero_strategy._ENOCH_JUNK

    hat = ItemTooltip(name="Traveler's Hat", category="armor", rarity="common", is_bag=False, stamina_cost=0.0, has_craft=True)
    sc_hat, rsn_hat = score_hero_offer(
        "enoch", hat, "traveler_s_hat", 3, False, 3, 28, 1, 5,
        board_item_ids=["simple_sickle", "harvest_pumpkin", "eyeball"], catalog=catalog,
    )
    assert sc_hat < 0.0, rsn_hat
    # Boundary: Banana stays a legal board item for Ronan (hero-scoped junk, not universal).
    assert not hero_policy.RONAN_POLICY.is_junk_board("Banana")
    assert validate_hero_policy(ENOCH_POLICY, catalog=catalog) == []


def test_social_tier_s_tokens_are_catalog_verified_and_wired() -> None:
    """sp-02: Every new 2026-12-19 Tier-S token matches a real catalog item and reaches HERO_PROFILES.tier_s."""
    catalog = load_full_catalog()
    names = [it.name.lower() for it in catalog.items.values()]
    for hero_id, tokens in _NEW_TIER_S.items():
        assert hero_id in _HERO_YOUTUBE_TIER_S
        prof = HERO_PROFILES[hero_id]
        for tok in tokens:
            assert tok in _HERO_YOUTUBE_TIER_S[hero_id], f"{tok!r} missing from _HERO_YOUTUBE_TIER_S[{hero_id!r}]"
            assert any(tok in nm for nm in names), f"Ghost token {tok!r} for {hero_id}"
            assert tok in prof.tier_s, f"{tok!r} not wired into HERO_PROFILES[{hero_id!r}].tier_s"
    # Parity: zero policy contradictions across all 19 heroes after the upgrade.
    for hid in HERO_PROFILES:
        assert not validate_hero_policy(get_hero_policy(hid), catalog=catalog), hid


def test_social_tier_s_offer_scoring_boundary() -> None:
    """sp-03: New Skara/Buzz cores score as hero Tier-S; the same item is not Tier-S for an unrelated hero."""
    catalog = load_full_catalog()
    maul = ItemTooltip(name="Main Event Maul", category="weapon", rarity="legendary", is_bag=False, stamina_cost=1.5, has_craft=False)
    sc_skara, r_skara = score_hero_offer("skara", maul, "main_event_maul", 8, False, 8, 36, 1, 6, catalog=catalog)
    sc_chana, _ = score_hero_offer("chana", maul, "main_event_maul", 8, False, 8, 36, 1, 6, catalog=catalog)
    assert sc_skara > sc_chana, r_skara
    assert "main event maul" not in HERO_PROFILES["chana"].tier_s

    starwing = ItemTooltip(name="Starwing", category="pet", rarity="legendary", is_bag=False, stamina_cost=0.0, has_craft=False)
    sc_buzz, r_buzz = score_hero_offer("buzz", starwing, "starwing", 8, False, 8, 36, 1, 6, catalog=catalog)
    sc_dorf, _ = score_hero_offer("dorf", starwing, "starwing", 8, False, 8, 36, 1, 6, catalog=catalog)
    assert sc_buzz > sc_dorf, r_buzz


def test_social_relic_unique_bonuses_and_chana_trap() -> None:
    """sp-04: Hero-aware Relic/Unique table: verified carries boosted, Chana skips Siphoning Chalice."""
    assert score_hero_relic_or_unique("chana", "Frostbite Ring Relic") > score_hero_relic_or_unique("chana", "Siphoning Chalice Relic")
    assert score_hero_relic_or_unique("chana", "Siphoning Chalice Relic") < 0.0
    # Boundary: Siphoning Chalice penalty is Chana-scoped only.
    assert "siphoning chalice" not in _TRAP_RELIC_UNIQUE_PENALTIES.get("pepper", {})
    # Boundary: Ronan still penalizes Frostbite Ring (armored hero), so the Chana boost did not leak.
    assert score_hero_relic_or_unique("ronan", "Frostbite Ring Relic") < score_hero_relic_or_unique("chana", "Frostbite Ring Relic")

    assert score_hero_relic_or_unique("pepper", "Charcuterie Shield Unique") >= 5.0
    assert score_hero_relic_or_unique("skara", "Champion's Laurels Unique") >= 6.0
    assert score_hero_relic_or_unique("buzz", "Buzzing Bungalow Unique") >= 6.5
    assert score_hero_relic_or_unique("dorf", "Dark Iron Anvil Unique") >= 6.0
    assert score_hero_relic_or_unique("enoch", "Bloodsucker's Visage Unique") >= 4.0
    assert score_hero_relic_or_unique("nymphedora", "Rat King's Crown Relic") > score_hero_relic_or_unique("dorf", "Rat King's Crown Relic")
    for hero in ("chana", "skara", "buzz"):
        assert _HERO_RELIC_UNIQUE_BONUSES.get(hero), f"{hero} still has no relic/unique bonuses"


def test_social_boon_weights_snowballer_borrowed_vigor_pantry_power() -> None:
    """sp-05: Snowballer (Chana), Borrowed Vigor (Mycella), Pantry Power (Buzz) boon weights."""
    assert score_hero_boon("chana", "Snowballer") >= 5.5
    assert score_hero_boon("mycella", "Borrowed Vigor") >= 5.0
    assert score_hero_boon("buzz", "Pantry Power") >= 4.5
    assert "snowballer" in _HERO_EXTRA_BOONS["chana"]
    # Boundary: Snowballer extra weight is Chana-scoped.
    assert "snowballer" not in _HERO_EXTRA_BOONS.get("pepper", {})
