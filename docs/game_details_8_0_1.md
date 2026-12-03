# Backpack Brawl 8.0.1 — Official Game Details & Daily Revenue Playbook

Derived directly from the 73 training screenshots (`data/training_rewards/`, 2026-12-02).

## 1. Official Combat Mechanics (`Game Details`)

### Core Stats & Timers
- **Health / Max Health:** First hero to lose all health loses. Gaining max health also increases current health.
- **Armor:** Absorbs 1 damage per point.
- **Cooldown:** Time between item activations.
- **Stamina:** Used by weapons to attack. **Base regeneration: 1 stamina per second.**
- **Accuracy / Critical Hit Chance / Critical Damage:** Accuracy determines hit vs miss; crits add Critical Damage on top of normal damage.
- **Fatigue:** Starts at **30 seconds**, dealing increasing damage over time.
- **Time of Day:**
  - **Dawn:** starts at `0s`
  - **Day:** starts at `10s`
  - **Dusk:** starts at `20s`
  - **Night:** starts at `30s`
- **Stun / Disable / Invulnerability:** Stun freezes cooldown of all non-stun-immune items; Disable freezes one item; Invulnerability prevents damage (can still be stunned, debuffed, or lose max health).

### Buffs
- **Empower:** Weapon damage `+1`.
- **Haste:** All items `1%` faster per stack.
- **Lifesteal:** Steals `1` HP on weapon damage (capped by damage dealt).
- **Luck:** Increases accuracy and Critical Hit Chance `+1%`.
- **Mana:** Resource consumed by mana items.
- **Regeneration:** Gain `1` HP every `2` seconds.
- **Thorns:** Deals `1` damage back when hit by a melee attack (capped by damage taken).

### Debuffs
- **Poison:** Deals `1` damage every `2` seconds.
- **Bleed:** Increases critical damage taken by `1%`; deals `1` damage every `3` seconds; **ignores armor**.
- **Burn:** Deals `1` damage every `1` second; removes `1` Burn stack each tick.
- **Chill:** All items `1%` slower per stack.
- **Blind:** Lowers accuracy.
- **Curse:** Healing & max health gains `-1%`; Critical Hit Chance `-1%`.
- **Insanity:** Removes `1` stamina every `3` seconds; increases damage taken by `+1%`; **not prevented by Resist Debuff**.

### Item Indicators
- **Bolts:** Remaining ammo on Bolts.
- **Dodge:** Next attack misses and consumes `1` Dodge charge.
- **Potion Capacity:** Remaining uses on Potions.
- **Resist Debuff:** Debuffs an item can resist.
- **Seals:** Seals gained by an item (stops gaining once used).
- **Souls:** Souls trapped by an item.
- **Static:** Static charges on an item (`Discharge` clears charges and triggers effect).

---

## 2. Daily Revenue Surfaces & Zero-Spend Safety Rules

| Surface | Entry (Emulator 1080×2400) | Cadence | Automated Action | Hard Safety Guard |
|---|---|---|---|---|
| **Chests** | `(0.090, 0.168)` | Every **3h** + after wins | Open Free Chest, Bronze/Silver/Gold Victory Chests (`Open` / `Open x50`), Bonus Chest `Claim!` (`>=100/100`) | Active green `Open`/`Open xN` only |
| **Endless Riches** | `(0.910, 0.408)` | Daily / badge | Chain active green `Free` & `Claim!` nodes (coins, gems, pickaxes, chests) | **Hard stop** on first `$X.XX` paywall |
| **Quests** | `(0.910, 0.168)` | Every **30m** / badge | Claim Weekly (`1..10`) & Daily (`4..20` -> `+10 Gems`) reward chests (`Open xN`), parse active quests for ladder scheduler | Never taps paid `Refill Quests` |
| **Yule Event** | `(0.910, 0.494)` | Daily / badge | Claim free `Stocking` (`Claim!`) + glowing white-bordered `Advent Calendar` day tiles | Rejects cookie/gem/dollar prices |
| **Store** | `(0.100, 0.953)` | Every **3h–5h** / badge | Claim `Free Gift` (`10 Gems` + `1300 Coins`); buy coin-only `Daily Deals` (`<=6500` coins, `coins >= 20,000` reserve) + Ad-Free `3/3` refresh | Strictly scoped between `Daily Deals` & `Free Gift`; never touches `$` Limited Offers or Gem Chests |
| **Wild Garden** | `(0.910, 0.247)` | Every **1h** / badge | `Harvest All`, plant in-stock seeds on `+` plots, `Visitors` green `Give`, `Flower Market` free `Claim!` seeds | Zero gem spend; exits cleanly via Home house `(0.052, 0.960)` |
| **Relic Mining** | `(0.300, 0.953)` → `Relics` | When `pickaxes >= 10` | Cycle `x10`/`x25`/`MAX` multiplier, `Mine N`, tap 4×3 stones until 3 match, claim `250/250` bonus chest | Earned pickaxes only |
| **Events** | `(0.900, 0.953)` | Every **3h** / badge | Claim Free Event Ticket `x1` (left column only); play `Merge Madness` `Play Free!` via Expectimax 2048 AI | Never taps `80`/`300` Gem ticket packs |
| **Paid Portrait Offer** | `(0.910, 0.330)` | **NEVER** | Explicitly excluded (Red-X on `Homepage.png`) | Never tapped |
