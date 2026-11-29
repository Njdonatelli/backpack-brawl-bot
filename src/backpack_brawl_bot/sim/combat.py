"""Deterministic tick-based combat simulator for Backpack Brawl."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import GridState, ItemDef

DEFAULT_DT: float = 0.25
MAX_COMBAT_SECONDS: float = 60.0
FATIGUE_START_SECONDS: float = 30.0
STATUS_TICK_INTERVAL: float = 2.0


class CombatEvent(BaseModel):
    """Single notable event recorded when combat tracing is enabled."""

    time_s: float
    actor: str
    item_id: str
    kind: str
    value: float = 0.0
    detail: str = ""


class CombatResult(BaseModel):
    """Summary outcome of a single deterministic combat simulation."""

    won: bool
    duration_s: float
    player_hp_remaining: float
    opponent_hp_remaining: float
    player_armor_remaining: float
    opponent_armor_remaining: float
    player_damage_dealt: float
    opponent_damage_dealt: float
    player_stamina_starved_ticks: int
    opponent_stamina_starved_ticks: int
    player_star_hits: int = 0
    opponent_star_hits: int = 0
    fatigue_damage_total: float = 0.0
    events: list[CombatEvent] = Field(default_factory=list)


@dataclass(slots=True)
class _ActiveItem:
    """Precomputed combat parameters for a single placed item."""

    item_id: str
    cooldown: float
    next_trigger_s: float
    stamina_cost: float
    damage_min: float
    damage_max: float
    accuracy: float
    crit_chance: float
    crit_damage: float
    armor_gain: float
    thorns_gain: float
    heal_amount: float
    poison_apply: float
    burn_apply: float
    curse_apply: float
    bleed_apply: float
    lifesteal_gain: float
    is_weapon: bool


@dataclass(slots=True)
class _CombatantState:
    """Mutable per-tick state of one combatant."""

    name: str
    max_hp: float
    hp: float
    armor: float
    max_stamina: float
    stamina: float
    stamina_regen: float
    crit_damage_bonus: float
    items: list[_ActiveItem]
    star_hits: int = 0
    thorns: float = 0.0
    poison: float = 0.0
    burn: float = 0.0
    bleed: float = 0.0
    curse: float = 0.0
    regen: float = 0.0
    lifesteal: float = 0.0
    damage_dealt: float = 0.0
    stamina_starved_ticks: int = 0
    extra_events: list[CombatEvent] = field(default_factory=list)


def _tags_match(required: tuple[str, ...], item_tags: tuple[str, ...]) -> bool:
    """Return True if `required` is empty or overlaps `item_tags`."""
    if not required:
        return True
    lower_tags = {t.lower() for t in item_tags}
    return any(req.lower() in lower_tags for req in required)


def _extract_hero_stats(hero: Any | None, round_num: int = 1) -> tuple[float, float, float, float, float]:
    """Extract (max_hp, starting_armor, max_stamina, stamina_regen, crit_dmg_bonus) from HeroDef."""
    if hero is None:
        base_hp = 100.0 + (round_num - 1) * 6.0
        return base_hp, 10.0, 5.5, 1.1, 0.5

    # Support multiple possible HeroDef field names gracefully.
    raw_hp = float(getattr(hero, "health", getattr(hero, "max_hp", getattr(hero, "base_hp", 100.0))))
    hp_scale = (round_num - 1) * 5.0
    max_hp = max(40.0, raw_hp + hp_scale)
    starting_armor = float(getattr(hero, "armor", getattr(hero, "starting_armor", 10.0)))
    max_stamina = float(getattr(hero, "stamina", getattr(hero, "max_stamina", 5.5)))
    stamina_regen = float(getattr(hero, "stamina_regen", 1.1))
    crit_dmg = float(getattr(hero, "critical_damage", getattr(hero, "crit_damage", 0.5)))
    if crit_dmg > 3.0:
        # Handle percentage form (e.g., 60.0 -> 0.60)
        crit_dmg = crit_dmg / 100.0
    return max_hp, starting_armor, max_stamina, stamina_regen, crit_dmg


def _compile_board_items(
    grid: GridState,
    catalog: Catalog,
) -> tuple[list[_ActiveItem], int]:
    """Compile a GridState into active combat items with bag and star bonuses."""
    cell_to_idx: dict[tuple[int, int], int] = {}
    valid_placed: list[tuple[int, ItemDef, tuple[tuple[int, int], ...]]] = []

    for p in grid.placed_items:
        item_def = catalog.items.get(p.item_id)
        if item_def is None or item_def.is_bag:
            continue
        idx = len(valid_placed)
        abs_cells = tuple((c.row, c.col) for c in p.occupied_cells(item_def))
        valid_placed.append((idx, item_def, abs_cells))
        for cell in abs_cells:
            cell_to_idx[cell] = idx

    star_bonus_by_idx: list[float] = [0.0] * len(valid_placed)
    total_star_hits = 0

    for src_idx, (p, (_, src_def, _)) in enumerate(
        zip(
            (p for p in grid.placed_items if p.item_id in catalog.items and not catalog.items[p.item_id].is_bag),
            valid_placed,
            strict=False,
        )
    ):
        for scell, star in p.star_cells(src_def):
            tgt_idx = cell_to_idx.get((scell.row, scell.col))
            if tgt_idx is None or tgt_idx == src_idx:
                continue
            tgt_def = valid_placed[tgt_idx][1]
            if _tags_match(star.tag_filter, tgt_def.tags):
                total_star_hits += 1
                bonus = max(0.5, float(star.bonus))
                # Both source and target benefit from active star synergies.
                star_bonus_by_idx[tgt_idx] += bonus
                star_bonus_by_idx[src_idx] += bonus * 0.4

    compiled: list[_ActiveItem] = []
    for idx, item_def, abs_cells in valid_placed:
        bag_bonus = 0.0
        for rc in abs_cells:
            entry = grid.bag_bonuses.get(rc)
            if entry is not None:
                b_tags, b_val = entry
                if _tags_match(b_tags, item_def.tags):
                    bag_bonus += float(b_val)

        star_bonus = star_bonus_by_idx[idx]
        speed_mult = 1.0 + min(0.85, bag_bonus * 0.03 + star_bonus * 0.04)
        power_scale = 1.0 + min(1.25, bag_bonus * 0.04 + star_bonus * 0.05)

        tags_lower = {t.lower() for t in item_def.tags}
        is_weapon = "weapon" in tags_lower or "melee" in tags_lower or "ranged" in tags_lower

        dmg_min = float(getattr(item_def, "damage_min", 0.0))
        dmg_max = float(getattr(item_def, "damage_max", 0.0))
        cooldown = float(getattr(item_def, "cooldown", 0.0))
        stamina_cost = float(getattr(item_def, "stamina_cost", 0.0))
        accuracy = float(getattr(item_def, "accuracy", 1.0))
        if accuracy > 1.5:
            accuracy = accuracy / 100.0
        accuracy = max(0.2, min(1.0, accuracy))
        crit_chance = float(getattr(item_def, "crit_chance", 0.05))
        if crit_chance > 1.0:
            crit_chance = crit_chance / 100.0
        crit_chance = max(0.0, min(0.95, crit_chance))
        crit_damage = float(getattr(item_def, "crit_damage", 0.5))
        if crit_damage > 3.0:
            crit_damage = crit_damage / 100.0

        armor_gain = float(getattr(item_def, "armor_gain", 0.0))
        thorns_gain = float(getattr(item_def, "thorns_gain", 0.0))
        heal_amount = float(getattr(item_def, "heal_amount", 0.0))
        poison_apply = float(getattr(item_def, "poison_apply", 0.0))
        burn_apply = float(getattr(item_def, "burn_apply", 0.0))
        curse_apply = float(getattr(item_def, "curse_apply", 0.0))
        bleed_apply = float(getattr(item_def, "bleed_apply", 0.0))
        lifesteal_gain = float(getattr(item_def, "lifesteal_gain", 0.0))

        has_explicit_effect = any(
            v > 0.0
            for v in (
                dmg_max,
                armor_gain,
                thorns_gain,
                heal_amount,
                poison_apply,
                burn_apply,
                curse_apply,
                bleed_apply,
                lifesteal_gain,
            )
        )

        # Fallback synthesis from base_power + tags when item has no explicit combat fields.
        if not has_explicit_effect:
            bp = max(1.0, float(item_def.base_power))
            if is_weapon:
                dmg_min = bp * 0.8
                dmg_max = bp * 1.25
                if cooldown <= 0.0:
                    cooldown = 1.6 if ("fast" in tags_lower or "dagger" in tags_lower) else 2.3
                if stamina_cost <= 0.0:
                    stamina_cost = 0.5 if ("fast" in tags_lower or "dagger" in tags_lower) else 1.0
            elif "armor" in tags_lower or "shield" in tags_lower:
                armor_gain = bp * 2.0
                if "spiked" in item_def.id or "thorns" in tags_lower:
                    thorns_gain = max(1.0, bp * 0.35)
                if cooldown <= 0.0:
                    cooldown = 3.2
            elif "food" in tags_lower or "potion" in tags_lower or "herb" in tags_lower or "fruit" in tags_lower:
                heal_amount = bp * 1.6
                if cooldown <= 0.0:
                    cooldown = 3.4
            elif "pet" in tags_lower or "bee" in tags_lower or "skull" in item_def.id:
                dmg_min = bp * 0.65
                dmg_max = bp * 1.05
                if "poison" in tags_lower or "bee" in tags_lower:
                    poison_apply = max(1.0, bp * 0.25)
                if "curse" in tags_lower or "skull" in item_def.id:
                    curse_apply = max(1.0, bp * 0.25)
                if cooldown <= 0.0:
                    cooldown = 2.6
            else:
                # Accessories, gems, relics contribute mild armor + heal/damage utility.
                armor_gain = bp * 0.8
                heal_amount = bp * 0.5
                if cooldown <= 0.0:
                    cooldown = 4.0

        if cooldown <= 0.0:
            cooldown = 2.5 if is_weapon else 3.5

        effective_cd = max(0.5, cooldown / speed_mult)
        flat_bonus = bag_bonus * 0.35 + star_bonus * 0.45

        compiled.append(
            _ActiveItem(
                item_id=item_def.id,
                cooldown=effective_cd,
                next_trigger_s=effective_cd,
                stamina_cost=max(0.0, stamina_cost),
                damage_min=(dmg_min * power_scale + (flat_bonus * 0.5 if dmg_max > 0 else 0.0)),
                damage_max=(dmg_max * power_scale + (flat_bonus * 0.7 if dmg_max > 0 else 0.0)),
                accuracy=accuracy,
                crit_chance=crit_chance,
                crit_damage=crit_damage,
                armor_gain=(armor_gain * power_scale + (flat_bonus * 0.5 if armor_gain > 0 else 0.0)),
                thorns_gain=thorns_gain * power_scale,
                heal_amount=(heal_amount * power_scale + (flat_bonus * 0.4 if heal_amount > 0 else 0.0)),
                poison_apply=poison_apply * power_scale,
                burn_apply=burn_apply * power_scale,
                curse_apply=curse_apply * power_scale,
                bleed_apply=bleed_apply * power_scale,
                lifesteal_gain=lifesteal_gain * power_scale,
                is_weapon=is_weapon or (dmg_max > 0.0 and stamina_cost > 0.0),
            )
        )

    return compiled, total_star_hits


def _apply_damage(
    attacker: _CombatantState | None,
    defender: _CombatantState,
    amount: float,
    bypass_armor: bool = False,
) -> float:
    """Apply damage to `defender`, returning HP damage dealt."""
    if amount <= 0.0:
        return 0.0
    # Curse amplifies incoming damage slightly (2% per stack, capped at +40%).
    curse_mult = 1.0 + min(0.40, defender.curse * 0.02)
    dmg = amount * curse_mult
    if attacker is not None:
        attacker.damage_dealt += dmg
    if not bypass_armor and defender.armor > 0.0:
        absorbed = min(defender.armor, dmg)
        defender.armor -= absorbed
        dmg -= absorbed
    if dmg > 0.0:
        defender.hp = max(0.0, defender.hp - dmg)
    return dmg


def _apply_heal(target: _CombatantState, amount: float) -> float:
    """Heal `target` up to max_hp, reduced by Curse stacks."""
    if amount <= 0.0 or target.hp <= 0.0:
        return 0.0
    # Curse reduces healing by 3% per stack, up to 60% reduction.
    curse_reduction = min(0.60, target.curse * 0.03)
    effective = amount * (1.0 - curse_reduction)
    before = target.hp
    target.hp = min(target.max_hp, target.hp + effective)
    return target.hp - before


def _trigger_item(
    actor: _CombatantState,
    target: _CombatantState,
    item: _ActiveItem,
    rng: random.Random,
    t: float,
    record_events: bool,
    events: list[CombatEvent],
) -> None:
    """Execute one item activation."""
    # Offensive hit
    if item.damage_max > 0.0:
        if rng.random() <= item.accuracy:
            low = min(item.damage_min, item.damage_max)
            high = max(item.damage_min, item.damage_max)
            raw = rng.uniform(low, high)
            is_crit = rng.random() < item.crit_chance
            if is_crit:
                raw *= 1.0 + max(item.crit_damage, actor.crit_damage_bonus)
            hp_dmg = _apply_damage(actor, target, raw, bypass_armor=False)
            if record_events:
                events.append(
                    CombatEvent(
                        time_s=round(t, 2),
                        actor=actor.name,
                        item_id=item.item_id,
                        kind="crit" if is_crit else "hit",
                        value=round(raw, 2),
                        detail=f"hp_dmg={hp_dmg:.1f}",
                    )
                )
            # Lifesteal on hit
            if actor.lifesteal > 0.0 and raw > 0.0:
                _apply_heal(actor, min(raw, actor.lifesteal))
            # Thorns retaliation on weapon hit
            if item.is_weapon and target.thorns > 0.0:
                _apply_damage(target, actor, target.thorns, bypass_armor=False)
        elif record_events:
            events.append(
                CombatEvent(
                    time_s=round(t, 2),
                    actor=actor.name,
                    item_id=item.item_id,
                    kind="miss",
                    value=0.0,
                )
            )

    # Defensive / recovery / buff effects
    if item.armor_gain > 0.0:
        actor.armor += item.armor_gain
    if item.thorns_gain > 0.0:
        actor.thorns += item.thorns_gain
    if item.heal_amount > 0.0:
        healed = _apply_heal(actor, item.heal_amount)
        if record_events and healed > 0.0:
            events.append(
                CombatEvent(
                    time_s=round(t, 2),
                    actor=actor.name,
                    item_id=item.item_id,
                    kind="heal",
                    value=round(healed, 2),
                )
            )
    if item.lifesteal_gain > 0.0:
        actor.lifesteal += item.lifesteal_gain

    # Status debuffs on target
    if item.poison_apply > 0.0:
        target.poison += item.poison_apply
    if item.burn_apply > 0.0:
        target.burn += item.burn_apply
    if item.bleed_apply > 0.0:
        target.bleed += item.bleed_apply
    if item.curse_apply > 0.0:
        target.curse += item.curse_apply


def _process_status_tick(
    actor: _CombatantState,
    opponent: _CombatantState,
) -> None:
    """Process periodic DoT/HoT stacks on `actor` (every 2.0s)."""
    if actor.regen > 0.0:
        _apply_heal(actor, actor.regen)
    if actor.poison > 0.0:
        _apply_damage(opponent, actor, actor.poison, bypass_armor=True)
    if actor.bleed > 0.0:
        _apply_damage(opponent, actor, actor.bleed, bypass_armor=True)
    if actor.burn > 0.0:
        _apply_damage(opponent, actor, actor.burn, bypass_armor=False)
        actor.burn = max(0.0, actor.burn - 1.0)


def simulate_combat(
    player_grid: GridState,
    opponent_grid: GridState,
    catalog: Catalog,
    *,
    player_hero: Any | None = None,
    opponent_hero: Any | None = None,
    round_num: int = 1,
    seed: int = 0,
    dt: float = DEFAULT_DT,
    max_seconds: float = MAX_COMBAT_SECONDS,
    fatigue_start_s: float = FATIGUE_START_SECONDS,
    record_events: bool = False,
    player_hp_override: float | None = None,
    opponent_hp_override: float | None = None,
    player_armor_override: float | None = None,
    opponent_armor_override: float | None = None,
) -> CombatResult:
    """Run a deterministic tick-based combat simulation between two boards."""
    rng = random.Random(seed)

    p_hp, p_armor, p_stam, p_regen, p_crit = _extract_hero_stats(player_hero, round_num)
    o_hp, o_armor, o_stam, o_regen, o_crit = _extract_hero_stats(opponent_hero, round_num)

    if player_hp_override is not None:
        p_hp = player_hp_override
    if opponent_hp_override is not None:
        o_hp = opponent_hp_override
    if player_armor_override is not None:
        p_armor = player_armor_override
    if opponent_armor_override is not None:
        o_armor = opponent_armor_override

    p_items, p_stars = _compile_board_items(player_grid, catalog)
    o_items, o_stars = _compile_board_items(opponent_grid, catalog)

    player = _CombatantState(
        name="player",
        max_hp=p_hp,
        hp=p_hp,
        armor=p_armor,
        max_stamina=p_stam,
        stamina=p_stam,
        stamina_regen=p_regen,
        crit_damage_bonus=p_crit,
        items=p_items,
        star_hits=p_stars,
    )
    opponent = _CombatantState(
        name="opponent",
        max_hp=o_hp,
        hp=o_hp,
        armor=o_armor,
        max_stamina=o_stam,
        stamina=o_stam,
        stamina_regen=o_regen,
        crit_damage_bonus=o_crit,
        items=o_items,
        star_hits=o_stars,
    )

    events: list[CombatEvent] = []
    t = 0.0
    next_status_s = STATUS_TICK_INTERVAL
    next_fatigue_s = fatigue_start_s + 1.0
    fatigue_tick = 0
    fatigue_total = 0.0
    eps = 1e-9

    while t < max_seconds - eps and player.hp > 0.0 and opponent.hp > 0.0:
        t += dt

        # Continuous stamina regeneration
        player.stamina = min(player.max_stamina, player.stamina + player.stamina_regen * dt)
        opponent.stamina = min(opponent.max_stamina, opponent.stamina + opponent.stamina_regen * dt)

        # Trigger ready items for player, then opponent
        for actor, target in ((player, opponent), (opponent, player)):
            if actor.hp <= 0.0 or target.hp <= 0.0:
                break
            for item in actor.items:
                if t + eps >= item.next_trigger_s:
                    if item.stamina_cost > 0.0 and actor.stamina + eps < item.stamina_cost:
                        actor.stamina_starved_ticks += 1
                        item.next_trigger_s = t + dt
                        continue
                    if item.stamina_cost > 0.0:
                        actor.stamina = max(0.0, actor.stamina - item.stamina_cost)
                    _trigger_item(actor, target, item, rng, t, record_events, events)
                    item.next_trigger_s = t + item.cooldown
                    if target.hp <= 0.0 or actor.hp <= 0.0:
                        break

        if player.hp <= 0.0 or opponent.hp <= 0.0:
            break

        # Periodic status tick every 2.0s
        if t + eps >= next_status_s:
            _process_status_tick(player, opponent)
            _process_status_tick(opponent, player)
            next_status_s += STATUS_TICK_INTERVAL

        if player.hp <= 0.0 or opponent.hp <= 0.0:
            break

        # Fatigue ramp after 30s
        if t + eps >= next_fatigue_s:
            fatigue_tick += 1
            fatigue_dmg = float(fatigue_tick) * 1.5
            _apply_damage(None, player, fatigue_dmg, bypass_armor=True)
            _apply_damage(None, opponent, fatigue_dmg, bypass_armor=True)
            fatigue_total += fatigue_dmg
            if record_events:
                events.append(
                    CombatEvent(
                        time_s=round(t, 2),
                        actor="fatigue",
                        item_id="fatigue",
                        kind="fatigue",
                        value=round(fatigue_dmg, 2),
                    )
                )
            next_fatigue_s += 1.0

    # Determine winner
    if player.hp > 0.0 and opponent.hp <= 0.0:
        won = True
    elif opponent.hp > 0.0 and player.hp <= 0.0:
        won = False
    else:
        p_ratio = player.hp / max(1.0, player.max_hp)
        o_ratio = opponent.hp / max(1.0, opponent.max_hp)
        if abs(p_ratio - o_ratio) > 1e-6:
            won = p_ratio > o_ratio
        else:
            won = player.damage_dealt >= opponent.damage_dealt

    return CombatResult(
        won=won,
        duration_s=round(t, 2),
        player_hp_remaining=round(player.hp, 2),
        opponent_hp_remaining=round(opponent.hp, 2),
        player_armor_remaining=round(player.armor, 2),
        opponent_armor_remaining=round(opponent.armor, 2),
        player_damage_dealt=round(player.damage_dealt, 2),
        opponent_damage_dealt=round(opponent.damage_dealt, 2),
        player_stamina_starved_ticks=player.stamina_starved_ticks,
        opponent_stamina_starved_ticks=opponent.stamina_starved_ticks,
        player_star_hits=player.star_hits,
        opponent_star_hits=opponent.star_hits,
        fatigue_damage_total=round(fatigue_total, 2),
        events=events,
    )
