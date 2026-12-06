# Backpack Brawl — Full 19-Hero Strategy Assessment

**→ Takeaway:** Every playable character (all **19 heroes**, including Season 6 **Skara**, Season 7 **Mycella**, and Season 8 **Maximus**) has been audited from `backpackbrawl.wiki.gg` and official `backpackbrawl.com` item pages (**1,144 items** verified, **0** missing abilities or shapes).

**Dataset status:** `data/official_encyclopedia.json` now stores all **19 heroes** and **1,144 items**; `data/wikigg_items.json` (`942` items) has all **94** missing shapes and **97** missing abilities backfilled.

**Bot coverage gap:** Only **2 of 19 heroes** (**Ronan**, **Enoch**) have explicit hand-tuned scorers in `hero_strategy.py`; **16** use generic auto-seeded profiles, and **Maximus** is **missing entirely** from `HERO_PROFILES`.

---

## 1. Archetype Grouping & Meta Overview

**→ Takeaway:** All 19 heroes cluster into 5 mechanical families with distinct bag, stamina, and star-layout demands.

**1. Fortresses & Counter-Punchers**
**Ronan**, **Kragg**, **Maximus**. Win by stacking **Armor**, **Resist**, **Block**, **Thorns**, or **Invulnerability** windows while punishing multi-hitters.

**2. High-Speed Crit & Bleed Rush**
**Nymphedora**, **Skara**, **Harkon**, **Sage**. Win with **Haste**, **Crit Chance/Damage**, **Bleed**, or low-HP **Berserk** spikes before engines scale.

**3. Mana & Status Engines (DoT / Control)**
**Chana**, **Celeste**, **Zahir**, **Hob Gang**. Win by chaining **Mana**, **Static Discharge**, **Burn/Chill**, **Day/Night Bargains**, or **Heists/Sabotage**.

**4. Swarm, Pet & Food/Plant Sustain**
**Buzz**, **Enoch**, **Fern**, **Mycella**, **Pepper**. Win by scaling **Max Health**, **Regeneration**, **Lifesteal**, **Ingredient Absorption**, and dense **Star-web** pet/plant triggers.

**5. Resource Generators & Late-Game Builders**
**Dorf**, **Tink**, **Morrow**. Win by converting shop-entry generation (**Mining**, **Parts**, **Fishing**) into overwhelming **Mythic** item value by R10+.

---

## 2. Character-by-Character Strategy Profiles (A–Z)

### Buzz — Apiarist Extraordinaire
**→ Takeaway:** Swarm-pet and **Plant/Poison/Thorns** snow-baller; pack **Stinger Collector** with fast-activating **Bees** and **Flowers** while protecting **31** star-bearing interactions.

**Starting Kit & Stat:** Start-of-combat **Thorns +1**. Starts with **Medium Bag**, **Stinger Collector** (25% chance on inside activation to inflict **1 Poison**), **Sunflower**, **Poppy**, **Honey Bee**.

**Core Win Conditions:**
- **Bee Swarm Disable:** Scale **Queen Bee** (`Champion Bee + Champion's Syrup`) + **Bombus** / **Pollen Palace** to buff starred Bees (+Damage, +Crit) and chain 1.5s enemy **Disable**.
- **Plant/Butterfly Mana Ramp:** Forge **Wildflower Symphony** (`Buzzing Bouquet + Beautiful Bouquet`) and **Starwing** (`Ruby Admiral + Amethyst Dancer + Sapphire Morpho`) for massive **Max Health**, **Cleanse**, and **Buff** scaling.
- **Bramble/Thorns Melee:** Craft **Spiked Whip** (`Bramblebat + Thorned Crown`, `38-62` dmg, `2.2` stam) surrounded by starred **Bramble** for **Lifesteal + Poison + Thorns**.

**Placement & Economy:** Most Buzz boards are **low-stamina Pet/Plant webs** (only **Spiked Whip / Bramblebat** spend heavy stamina). Prioritize **Honey Bee** merge space and starred **Insect/Flower** adjacency; avoid over-buying generic melee weapons.

**Counters & Bot Gap:** Vulnerable to heavy **Thorns** (multi-hitting Bees die to Ronan/Kragg) and **Cleansing** boards. **Bot gap:** Generic `swarm` profile lacks Bee-tier merge scoring, Flower shop-gen valuation, and Mana-butterfly gating.

---

### Celeste — The Storm Unleashed
**→ Takeaway:** **Static Discharge** burst engine (`39/40` items touch **Static**); cluster fast-activating items inside **Recharge Rucksack** and aim **34** star-bearing pieces to feed **Discharge** thresholds.

**Starting Kit & Stat:** Start-of-combat **Empower +1**. Starts with **Medium Bag**, **Recharge Rucksack** (20% chance on inside activation for all items inside to gain **+1 Static**), **Thunderfork**, **Spark**.

**Core Win Conditions:**
- **Static Spear/Focus Carry:** Craft **Thunderstorm Spear** (`Thunder Sword + Stormcloud Staff`, `1-65` dmg, `1.8` stam, Discharge 24) or **Hurricane Focus** (`Hailstorm Scepter + Stormstrike Gavel`, `1-54` dmg, uses `5 Mana` for `12 Static`).
- **Spell-Storm Codex:** Build **Rolling Thunder Tablet** (`Chain Lightning Codex + Thunderbolt`, `1-99` dmg + **Disable**) paired with **Stormbreaker Armor** (`100 Armor`, `10 Resist`, `-30%` damage taken) and **Flashy Boots** (`+1 Stamina, +2 Haste, +3 Static`).

**Placement & Economy:** **34 of 40** Celeste items carry stars — star alignment is her #1 multiplier. Balance **Mana** generation (**Arcane/Mana** items) for **Hurricane Focus / Rolling Thunder**, and cap stamina weapons at `1-2` (`Thunderstorm Spear` needs `0.64 stam/s`).

**Counters & Bot Gap:** High variance (`1-65` / `1-99` damage rolls) loses early tempo without **Crit/Luck** or **Shock Gloves** (`+20% Acc, +10% Crit`). **Bot gap:** Generic `scaling` profile doesn't model **Static** threshold math or `{{NItem}}` synergies (just backfilled!).

---

### Chana — Fire and Frost
**→ Takeaway:** Dual-element **Mana** caster (`28` Mana items, `22` Burn items); feed **Wizard's Pouch** + **Starbloom** stars first, then commit to either **Burn Burst** or **Chill/Slow Lockdown**.

**Starting Kit & Stat:** Start-of-combat **Chill +3**. Starts with **Medium Bag**, **Wizard's Pouch** (35% chance on inside activation to gain **+1 Mana**), **Searing Wand**, **Starbloom** (+2 Mana at Dawn, 35% on starred activation).

**Core Win Conditions:**
- **Pyro Backdraft Burst:** Craft **Conflagration Staff** (`Cinderstaff + Phoenix Scroll`, removes `3 Buff` + `8 Burn`) + **Wand of Backdraft** (deals `3 dmg` per Burn on enemy) + **Fire Vortex**.
- **Perma-Chill Control:** Craft **Cryoblaze Staff** (`Frostbite Wand + Critical Focus`) + **Sigil of Eternal Frost** + **Wild Magic Scroll** (`Arcane + Phoenix + Frost Scroll`) to lock enemy cooldowns.
- **Mana Barrier Sustain:** **Cosmos Ward** (`Elemental Barrier + Starlight Potion`, `44 Armor`, `30 Mana`, `+9 Max HP/s` for `10s`) solves Chana's fragility.

**Placement & Economy:** Surround **Starbloom** (`1x2`, `6` stars!) with fast **Wands/Pets/Scrolls** inside **Wizard's Pouch**. **Conflagration (`0.65 stam/s`)** and **Cryoblaze (`0.64 stam/s`)** demand stamina moderation — never run 3 staves without **Starlight Potion** / **Mana Stew**.

**Counters & Bot Gap:** Hard-countered by **Cleanse** (**Ronan Knight's Blessing**, **Maximus Atonement Grail**, **Tink Mana Recycler**). **Bot gap:** Generic `dot` profile under-weights **Mana** supply-to-spend ratio and **Starbloom** 6-star centering.

---

### Dorf — Ores, Gems, and Minerals
**→ Takeaway:** Economy & **Armor/Crit/Burn** forging powerhouse; keep a **Tool** inside **Reinforced Mining Bag** every shop entry so free **Ores/Gems** fund **Mythic** crafts.

**Starting Kit & Stat:** Start-of-combat **Luck +2**. Starts with **Medium Bag**, **Reinforced Mining Bag** (adds `+1` throw to **Minerals** inside; if a **Tool** is inside on shop enter -> **Go Mining**), **Rusty Forge Hammer**, **Iron Chisel**, **Iron Ore**.

**Core Win Conditions:**
- **Gemforged Melee & Armor:** Craft **Gemforged Warpick** (`Adamantite Axepick + Amethyst + Ruby`, strips `16 Armor` + `4 Buff`), **Gemstone Forge Hammer** (`+10 Armor`, `+3 Mana`, buffs starred Melee), and **Gem-Studded Forgeplate** (`150 Armor`, `10 Resist`, `-30%` dmg).
- **Heart of the Mountain Exodia:** Combine all 5 gems (`Diamond + Amethyst + Emerald + Ruby + Sapphire`) for permanent `+4 Mana, +3 Regen, +2 Haste, +2 Empower` every `5s` + mineral buffs.
- **Blast/Burn Bomb Pivot:** **Blast Furnace Bellows** + **Lumps of Coal** + **Grandma's Dusty Blast Box** (`+50%` faster starred Bombs).

**Placement & Economy:** **Mandatory invariant:** Always seat a **Tool** (`Pickaxe`/`Hammer`/`Shovel`) inside **Reinforced Mining Bag** before leaving shop! Sell surplus low-tier ores once slots tighten; **Gold Attuned Shovel** (`Dig for Gold`) prints economy.

**Counters & Bot Gap:** Slow early turns (R1–R4) if Mining RNG whiffs weapons. **Bot gap:** Generic `builder` profile has zero logic for keeping a **Tool** inside **Reinforced Mining Bag** or prioritizing 5-gem **Heart of the Mountain** paths.

---

### Enoch — The Harvestman
**→ Takeaway:** **Max Health**, **Curse**, **Blind**, and **Soul-scaling** attrition king; protect **Scythe** craft progression and food-chained **Harvest Pumpkins** inside **Pumpkin Patch**.

**Starting Kit & Stat:** Start-of-combat **Curse +2**. Starts with **Medium Bag**, **Pumpkin Patch** (20% chance on inside hit to gain **+1 Regen** + shop trigger), **Simple Sickle** (traps **Souls**, `+0.25 dmg/Soul`), **Harvest Pumpkin** (`+5 Max HP`, `+10%` faster per adjacent distinct **Food**).

**Core Win Conditions:**
- **Reaper Scythe Carry:** `Simple Sickle -> Grim Scythe -> Soulharvester -> Reaper's Judgment` (`Soulharvester + Werewolf Paw`, `46-54` dmg, traps Souls, steals `20 Max HP`, inflicts `4 Curse`).
- **Curse/Buff-Steal Control:** **Bucket of Nightmares** (`Trick-or-Treat Bucket + Black Cat + Cursed Candy`) + **Crowbane** (`Scarecrow + Black Cat`, steals `20 Max HP` + `2 Buff` at Dawn/Day) + **Cat-o-Lantern**.
- **Mask/Pet Synergy:** **Bat Visor** (`32 Armor` per starred Pet) or **Purrfect Mask** (scales **Cats** via **Luck**) or **Bloodsucker's Visage** (**Lifesteal** on Melee/Pet crits).

**Placement & Economy:** **Target 52 bag cells.** Never pair duplicate Food types next to **Harvest Pumpkin** (needs **distinct** Food types). Cap stamina weapons strictly around **Reaper's Judgment (`0.65 stam/s`)**; use **Bats/Cats** for zero-stamina Soul & Curse scaling.

**Counters & Bot Gap:** Vulnerable to early **R1–R3 burst** before Soul/HP pools snowball and heavy **Cleanse** neutralizing **Curse/Blind**. **Bot status:** **Explicit scorer implemented** (`target_bag_cells=52`), solid baseline — needs new **Cemetery Sweeper** (`Scarecrow` / `Flying Broomstick` craft ingredient) wired into `catalog_compiled.json`.

---

### Fern — Oakheart Guardian
**→ Takeaway:** **Bloom** tempo and **Max Health / Regeneration / Cleanse** scaler; protect and water **Oakheart Acorn** all the way to **Mature Oakheart** while syncing **Bloomers** with **Horn/Bird** triggers.

**Starting Kit & Stat:** Start-of-combat **Thorns +1**. Starts with **Medium Bag**, **Barkweave Basket** (40% chance on Plant/Pet activation for `+3 Max HP`), **Goldcrest** (triggers starred **Bloomers** every `3s`), **Oakheart Acorn** (grows every 2 shops), **Heartleaf**.

**Core Win Conditions:**
- **Mature Oakheart + Regrowth Wall:** Evolve `Acorn -> Sprout -> Sapling -> Young Oakheart (+2 Water Potions) -> Mature Oakheart (+Large Water Potion)` (`Cleanse 2 + Heal 16` per starred Plant/Pet every `9s`), backed by **Regrowth Barrier** (`+70 Max HP, +5 Regen` every time-of-day shift!).
- **Bloom Engine:** Chain **Crownwood Lur**, **Heartstring Lyre** (`6s` Bloom every `6s`), **Lanternbug** (`12 Burn` + Bloom), and **Grovekeeper Crown** (`+1 Empower/Pet`).
- **Oakblood Bleed-Crit Carry:** **Oakblood Glaive** (`Bloodwood Spear + Heartwood`, `24-32` dmg, `+20 Max HP` & permanent `+2% Crit Dmg` on crit) + **Nightsong Raven**.

**Placement & Economy:** Never sell **Oakheart** growth stages or **Water Potions** before **Mature Oakheart** completes! Surround **Mature Oakheart** and **Goldcrest/Lyre** with **Plant/Pet Bloomers** inside **Barkweave Basket**.

**Counters & Bot Gap:** Weak against **Anti-Heal / Regen removal** (**Sage Bolts**, **Enoch Curse**). **Bot gap:** Generic `scaling_sustain` profile does not protect **Oakheart** evolution stages or value **Water Potion** craft-locking for Fern.

---

### Harkon — Berserking
**→ Takeaway:** High-risk **low-HP Berserker** (`<50%` & `<20%` thresholds) with massive **Stamina-hungry Mythic axes**; must build **Stamina sustain** and **Max HP / Invulnerability** or gas out immediately.

**Starting Kit & Stat:** Start-of-combat **Empower +1**. Starts with **Medium Bag**, **Berserker Sack** (at `<20% HP`, become **invulnerable for 0.3s per item inside**!), **Fury Fungus** (`<50% HP`: `+1 Empower` per starred Melee), **Meat Cleaver** (`<50% HP`: `+12 Max HP`).

**Core Win Conditions:**
- **Mythic Charged-Strike Trifecta:** Combine **Deathbringer**, **Warbringer**, and **Doombringer** into **Ragnarok** (`34-42` dmg, `3.4` stam + `1` stam Charged Strike `+50%`), **Cataclysm** (`3.1` stam, 33% free attack), or **World's End** (`2.9` stam).
- **Bloodrage / Regen Sustain:** **Bear Visage** (`60 Armor`, `-25% Stun`, reduces enemy Crit Dmg), **Ancestral Spirit** (`+2 dmg` to starred items + `2 Regen`), **Bloodrage Axe** (`Heal 35` on crit), **Corrupted Shroom**.

**Placement & Economy:** **Extreme stamina danger:** **Ragnarok (`0.94 stam/s` + Charged Strike!)** and **Cataclysm (`0.97 stam/s`)** will starve any board without **Bananas / Stamina Potions / Ancient Grog / Endurance Potions**. Pack maximum **1x1** items inside **Berserker Sack** to extend `<20% HP` **Invulnerability** (`6` items = `1.8s` free lethal window!).

**Counters & Bot Gap:** Hard-countered by **Stamina drain** (**Sage Soulpiercer**, **Hob Gang Vault Drill**), **Blind**, and **Frost/Slow**. **Bot gap:** Generic `berserker` profile doesn't pack **1x1** count into **Berserker Sack** or enforce strict **Stamina-to-Mythic-Axe** ratios.

---

### Hob Gang — Three Goblins in a Trenchcoat
**→ Takeaway:** **Heist-quest**, **Potion-recycling**, and **Dart/Sabotage** trickster; slot active **Heists** into **Planner's Pack** and load **Darts/Bolts** into **Tactical Knapsack** to steal other heroes' signature gear!

**Starting Kit & Stat:** Start-of-combat **Poison +2**. Starts with **3 Hero Bags** — **Planner's Pack** (if a **Heist** is inside, Potions inside gain `+1` use!), **Tactical Knapsack** (adds `+1` quantity to Darts/Bolts inside on Day/Dusk/Night), **Grab Bag** (20% steal `1 HP`) — plus **Lockpick Dart** and **Simple Blowgun**.

**Core Win Conditions:**
- **Heist Reward Snowball:** Complete **28 hero-specific Heists** (`wikigg_heroes.json['heists']`) to steal cross-hero Epic/Legendary carries, then multiply them with **Partial Invisibility Cloak** (`Trusty Trench Coat + Ingobnito Mask + Ethereal Cloak`, steals `10 Max HP` per starred **cross-hero** item!).
- **Dart & Sabotage Tempo:** Craft **Harper-Sonic Dart Sling** (`Tactical Blowgun + Discordant Harp`) + **Vitri-Oil Vault Drill** (`Unsafe Safe Cracker + Oil of Vitriol`, steals `0.25 Stamina`, **Sabotages 4 enemy weapons**!).
- **Infinite Potion Loop:** **Concentrated Dilution Liquid** + **Planner's Pack** + **Oil of Vitriol** / **Premeditated Stinkbomb**.

**Placement & Economy:** Hob Gang starts with **3 specialized bags** — bag-role placement matters more here than any other hero (**Heist + Potions** in Planner's Pack, **Darts + Armor** in Tactical Knapsack, **Weapons** in Grab Bag).

**Counters & Bot Gap:** Fragile if Heist steps stall in shop without fulfilling requirements. **Bot gap:** Generic `trickster` profile does not track **Heist** step requirements (`Step2Require..Step4Require`) or sort items by the 3 distinct Hob Gang bags.

---

### Kragg — Snapping Monk
**→ Takeaway:** **Armor/Stamina-sustain** counter-attacker with **Bell**, **Buff-strip**, and **Multi-hit** pressure; seat heavy melee inside **Bag of Wilful Burden** (`30%` chance on hit for `+1 Stamina`) to fuel nonstop strikes.

**Starting Kit & Stat:** Start-of-combat **Armor +10** (highest base Armor start in the game!). Starts with **Medium Bag**, **Bag of Wilful Burden** (`30%` on Melee/Ranged hit to gain **+1 Stamina**), **Sturdy Stick**, **Water Potion**, **Rock**.

**Core Win Conditions:**
- **Flail & Bell Multi-Hit:** Craft **Flail of Atonement** (`Fortified Sanjiegun + Enlightened Bell`, removes `2 Buff`, gains `2 Buff + 1 Resist`, **70% free attack**!) + **Fists of Flame** (`Gloves of Power + Scroll of Fire`) + **Bellringer Beetle**.
- **Elemental Monk Sustain:** **Elemental Greatstaff** (`Tempered Ritual Staff + Weightless Stone`, cleanses `2 Debuff`, heals `8`, burns `3`) + **Elemental Confluence** (`+3 Haste, +3 Regen, +1 Empower, +2 Burn` every `5s`) + **Eternity Essence** (mass Buff-strip & Cleanse).
- **Monkey Scaling:** **Gurangutan** (`Zenpanzee + Holy Essence`, `+5%` speed per starred item, `+6 dmg` every time-of-day shift).

**Placement & Economy:** **Bag of Wilful Burden** makes Kragg one of the best **multi-weapon** stamina users (can sustain `1.5-1.8 stam/s` cleanly). Stack **Bells** and **Mala Necklace** (`-50% Stun` + damage reduction on Stun) against stun/crit rush.

**Counters & Bot Gap:** Weak against pure **Armor-piercing DoT** (**Poison/Bleed**) if Cleanse isn't online. **Bot gap:** Generic `tank` profile misses **Bag of Wilful Burden** stamina discount and **Bell / Buff-strip** scaling.

---

### Maximus — Hand of the Unblinking *(Season 8 — NEW!)*
**→ Takeaway:** **Armor + Blind + Burn + Seal + Invulnerability** paladin; stack **Light** items to supercharge **Templar's Backpack** and chain **Word of Divinity** (`2–4s` **Invulnerability**) into **Seal-crit** finishers!

**Starting Kit & Stat:** Season 8 hero (no `wiki.gg` hero page yet; official `backpackbrawl.com` verified!). Starts with **Medium Bag**, **Templar's Backpack** (40% chance on inside activation for `+2 Armor`; shop trigger if **Light** inside), **Spiked Mace** (`+10% Crit Dmg` on hit), **Lumen** (`+1 Resist`, counts as `1 Light`).

**Core Win Conditions:**
- **Invulnerable Light Paladin:** Forge **Word of Divinity** crafts — **Seraph Watcher** (`4s` Invulnerability at Dawn + Cleanse `3 Blind / 3 Debuff`), **Codex of Sins** (`25 Mana` + `2s` Invulnerability at Dusk), or **Exalted Ratriarch** (`3s` Invulnerability at Dawn & Night + `+12 dmg` to Rats!).
- **Seal + Crit Verdict:** Craft **Light's Justice** (`Radiant Arbiter + Heavenly Skull`, `+2 Seal` & `+5% Crit` per starred **Light**) or **Light's Vengeance** (`Penance Blade + Oil of Consecration`) + **Final Verdict** + **Eye of the Unblinking** (`+50% Crit Dmg` every time-of-day shift).
- **Armor + Blind/Burn Wall:** **Templar Breastplate** (`150 Armor`, `10 Resist`, `-30%` dmg) + **Lionheart Libram** (`80 Armor`, `24 Mana`) + **Blinding Halo** + **Heretic's Brand** (opponent's **Burn** never decays!).

**Placement & Economy:** **Light** tag density (`Lumen`, `Light` weapons/accessories) inside **Templar's Backpack** and around **Light's Justice** is Maximus's core multiplier. Moderate stamina weapons (`1.2–1.5` stam per `2.2–2.5s`) fit cleanly with `1-2` carries.

**Counters & Bot Gap:** **P0 CRITICAL BOT GAP:** **Maximus does not exist in `HERO_PROFILES` or `wikigg_heroes.json`!** Running Maximus currently falls back to `DEFAULT_HERO_PROFILE` with zero awareness of **Light**, **Seal**, **Word of Divinity**, or **Templar's Backpack**.

---

### Morrow — Dredge the Deep
**→ Takeaway:** **Fishing-economy** and **Max Health / Chill / Insanity** abyssal juggernaut; keep **Fish** inside **Cast Net** and **Briny Fish Basket** every shop turn to dredge **Writhing Tentacles** for **Mythic** crafts!

**Starting Kit & Stat:** Start-of-combat **Chill +3**. Starts with **Medium Bag**, **Briny Fish Basket** (50% on Fish activation for `+3 Max HP` + shop **Gull**), **Cast Net** (`+1 Luck` & `+5%` speed per Fish inside + Fishing!), **Coldfin Cod**, **Broken Oar**.

**Core Win Conditions:**
- **Writhing Tentacle Mythic Suite:** Convert dredged **Writhing Tentacles** into **Abyssal Embrace** (`+40 Max HP` per starred item!), **Squirming Bicorne** (`+115 Max HP`, Stamina/Haste/Luck), **Everdrift Anchor** (`54-104` dmg, scales with absorbed **Reef Knots**), and **The Voidcaller** (`Whispering Conch + 3x Writhing Tentacle`, steals `18 Max HP`, `3 Chill + 3 Insanity` + **Curse** on crit!).
- **Fish/Crustacean Speed Net:** **Bottom Trawl** (`Lobster Pot + Faulty Compass`, `+30%` speed to Fish/Crabs/Lobsters inside) + **Feathered First Mate** + **Flamescale Seadrake** (scales attack speed off opponent **Slow**).

**Placement & Economy:** **Never run `Tiny Kraken Tooth` (`4.6` stam!) or `Everdrift Anchor` (`2.5` stam) without `Coldfin Cod` / `Squirming Bicorne` / `Banana` stamina sustain.** Keep **Fish/Trawl** bags filled early so Fishing RNG rolls Abyssal items by R7+.

**Counters & Bot Gap:** High RNG variance early; vulnerable to R1–R5 aggro before **Abyssal** drops hit. **Bot gap:** Generic `rng` profile doesn't distinguish **Net/Trawl** Fish placement rules or prioritize **Writhing Tentacle** hoarding for Mythic crafts.

---

### Mycella — Voice of the Undergrowth *(Season 7 — Backfilled!)*
**→ Takeaway:** **Fungus-transformation**, **Ingredient-absorption**, and **Poison/Insanity/Lifesteal** swarm mage (`34/38` items have stars!); place **Spores** next to **Ingredients** on shop entry to sprout **Fleshcaps** and feed **Colony** pets!

**Starting Kit & Stat:** Season 7 hero (no `wiki.gg` hero page; all **38** items now verified from `backpackbrawl.com`). Starts with **Medium Bag**, **Sporeweaver's Sac** (25% on Fungus activation to steal `2 HP` + shop trigger), **Wooden Stick**, **2x Spore** (turns into **Fleshcap** on shop entry per starred **Ingredient**!).

**Core Win Conditions:**
- **Walkermelon / Fleshcap Absorb Pets:** Craft **Sentient Walkermelon** (`Armed Walkermelon + Mindcap Colony`, `+6 dmg`, `+4 Mana`, **transfers 5 Debuffs**, steals `10 HP`, strips `4 Buff`!) and **Apple Fritter Critter** (`Fleshcap Cluster + Donut`, absorbs `2 Ingredients` and triggers them on hit!).
- **Fungus Mana-Poison Engine:** **Inkblood Infestor** (`Staff of Infestation + Fleshcap Colony`, `+5%` speed, uses `6 Mana` to steal `3 Buff` + `3 Poison`), **Hivemind Snapper** (`60 Armor`, `+40 Max HP` per starred Pet/Fungus), **Rotcap Colony** (`50 Armor`, `15 Mana`, scales block per Fungus).
- **Unique Accelerators:** **Fungalmancer Focus** (skips `1.25s` cooldown on starred Fungus!), **Mindcap Crown** (**Insanity** per Fungus), **Spellcap Colony** (`+2 Mana` per Fungus).

**Placement & Economy:** **34 of 38** items have stars — Mycella is the most **star-placement-sensitive** hero alongside Celeste, Pepper, and Tink! Always star **Spores** and **Absorb** pets next to cheap **Ingredients** (`Rotten Apple`, `Spoiled Sausage`, `Donut`) before ending the shop turn.

**Counters & Bot Gap:** Vulnerable to heavy burst before **Fleshcap/Colony** chains evolve. **Bot gap:** Generic `balanced` profile (`wikigg_heroes.json` had `wiki_page_exists: false`) has zero **Spore-to-Ingredient** adjacency or **Absorb** feeding logic.

---

### Nymphedora — Critically Swift Hits
**→ Takeaway:** Pure **Haste + Crit + Blind** hyper-carry (`30/37` items carry stars); stack **Dragonleaf** stars around **Silverbark Bow -> Deathshot / Evergreen Arc** to end fights in `<12 seconds`!

**Starting Kit & Stat:** Start-of-combat **Haste +3**. Starts with **Medium Bag**, **Ranger's Satchel** (Dawn: `1 Blind` per **Dragonleaf** inside + hit proc), **Dragonleaf** (`+3 Haste` per starred Weapon/Pet at Dawn), **Light Bow** (50% **Hunter's Mark** = `+5 Luck` for `3s`).

**Core Win Conditions:**
- **Hyper-Crit Bow Carry:** Craft **Deathshot** (`Silverbark Bow + Quiver of Speed`, `+3 Haste`, **Hunter's Mark**, `+15%` faster & `+20%` crit on crit!) or **Evergreen Arc** (`Silverbark Bow + Dragonleaf Sapling`, `+3 Luck`, `+3 dmg`, Bleed per starred Dragonleaf).
- **Dagger/Bracer Burst:** **Dragonfang** (`Stalker's Shiv + Truefire Bracers`, `+20% Crit Chance` & `+50% Crit Dmg` every time-of-day shift!) + **Final Blow** / **Infinity Sight** / **Poison Arrows** (`Disable` on Ranged crit).
- **Quiver + Boots Tempo:** **Frost Quiver** (transfers `2 Slow` back to opponent!) + **Leafbound Striders** (`30 Armor`, `5 Haste`, `+1 Stamina` every `3.6s`).

**Placement & Economy:** **Dragonleaf** inside **Ranger's Satchel** simultaneously gives **Blind** AND **Haste** to adjacent Weapons. Because **Haste** accelerates weapon cooldowns, stamina burn spikes fast — keep **Leafbound Striders** or **Banana/Speed Essence** alongside `1` main Bow + `0–1` low-stam Shiv.

**Counters & Bot Gap:** Hard-countered by **Thorns** (**Ronan**, **Buzz**) and **Blind/Armor Walls** if fights drag past `20s`. **Bot gap:** Generic `speed` profile under-weights **Dragonleaf** placement inside **Ranger's Satchel** and **Haste-adjusted stamina drain**.

---

### Pepper — The Purrisian Chef
**→ Takeaway:** **Food-chain**, **Cooldown-skip**, and **Ingredient-Absorb** sustain engine (`34/40` items have stars!); pair **Knives** starring **Ingredients** inside **Cutting Board Bag** and feed **Perpetual Stew / Charcuterie Shield**!

**Starting Kit & Stat:** Start-of-combat **Regeneration +2**. Starts with **Medium Bag**, **Cutting Board Bag** (`40%` on Melee/Ranged/Rat hit for `+1 Max HP` per **Food** inside), **Paring Knife** (skips `0.8s` cooldown on starred **Ingredients**), **Potato** (`+10%` faster per adjacent distinct **Food**).

**Core Win Conditions:**
- **Absorb Super-Dishes:** Craft **Perpetual Stew** (`Mystery Stew + Butter + Spice`, `+5 Buff` & `+10 Max HP` + triggers all absorbed Ingredients!), **Charcuterie Shield** (`Cheese Board Buckler + Loaf of Bread + Spicy Sausage`, `16 Armor + 4 Buff + 2 Burn + 2 Debuff`), and **Head Chef's Skewer** (`Koneko Steel Knife + Campfire Skillet`, `33%` free attack + `3 Bleed` + absorbed triggers).
- **Cookbook / Drink / Rat Engines:** **Grandpaw's Cookbook** (activates ALL absorbed Ingredients on starred items every `7s`!), **Aged Grape Juice** + **Grape Juice Cask**, or **Cheese Wheel of Fortune** (**Rat** swarm crits).

**Placement & Economy:** **34 of 40** items carry stars! **Rule #1:** Adjacent **Foods** must be **different types** for `+10%` food-chain speed. **Rule #2:** Point **Paring / Koneko Steel Knife** stars directly at **Ingredients/Stews** for massive cooldown skips, and keep **Melee/Rats + Food** together inside **Cutting Board Bag**.

**Counters & Bot Gap:** Vulnerable to **Buff-strip** (**Ronan Excalibur**, **Kragg Flail**, **Tink Power Vacuum**) and **Curse/Anti-Heal**. **Bot gap:** Generic `sustain` profile does not model **distinct-Food adjacency** or **Absorb** ingredient feeding.

---

### Ronan — Sword, Board, and Thorns
**→ Takeaway:** **Armor + Block + Thorns + Bleed** bastion; secure **1–2 Shields** (`Spiked Shield -> Defender's Shield -> Unbreakable Wall`), **1–2 Bleed/Thorns Weapons**, and **Platemail -> Spinegrowth Breastplate** while wrapping bags around **Warrior Backpack**.

**Starting Kit & Stat:** Start-of-combat **Armor +5**. Starts with **Medium Bag**, **Warrior Backpack** (40% on inside activation for `+2 Armor`; shop **Cactus** synergy), **Training Blade** (strips `1 Buff`), **Cactus** (`+1 Thorns` on time-of-day shift).

**Core Win Conditions:**
- **Unbreakable Thorns Wall:** Forge **Unbreakable Wall** (`Knight's Aegis + Defender's Shield`, `100 Armor`, `50%` block `30 dmg`), **Spinegrowth Breastplate** (`Platemail + Thornwall`, `150 Armor`, `10 Resist`, `5 Thorns`, `-30%` dmg), **Ironwill Banner**, and **Shield Spikes** (`+2 Thorns` per `14 Armor` gained by starred items!).
- **Excalibur / Rhongomiant / Twinmaw Carry:** Forge **Excalibur** (`Champion's Ripper + Knight's Sigil`, `-0.5s` cd every shift, strips `4 Buff`, `+3 Empower`), **Rhongomiant** (`Errant Lance + Spiked Sickle`, `+6 dmg & +10% Crit` per starred **Cactus**!), or **Twinmaw** (`2x Fanged Blade`, `1.5s` cd, `4 Bleed + 1 Thorns`).

**Placement & Economy:** **Target 38 bag cells**; put highest-trigger-rate items (`Twinmaw`, `Cactrio`, `Shield Spikes`, `Bananas`) inside **Warrior Backpack**. Never skip early **Wooden Buckler + Tusk (`Spiked Shield`)** or **Wooden Sword + Cactus (`Jagged Blade`)** craft adjacency!

**Counters & Bot Gap:** Weak against pure **Armor-ignoring DoT** (**Poison/Burn/Bleed**) without **Knight's Blessing** (`Cleanse 2` per starred Armor). **Bot status:** **Explicit scorer implemented** (strongest hero in repo); newly fixed placement + bbox centering will unlock way more **Spiked Shield / Jagged Blade / Fanged Blade** crafts live!

---

### Sage — Poison and Blood
**→ Takeaway:** **Bolt-ammo**, **Katana counter-hit**, and **Anti-Regen Poison/Bleed** assassin; load **Bolts/Darts/Potions** into **Shadow Satchel** (`+1` quantity every time-of-day shift) and **Katanas** into **Radiance Satchel** (`-1` hit required!).

**Starting Kit & Stat:** Start-of-combat **Bleed +2**. Starts with **3 bags** — **Medium Bag**, **Radiance Satchel** (Katanas inside need `1` less hit to trigger), **Shadow Satchel** (adds `+1` quantity to Bolts/Darts/Potions inside on shift) — plus **Hand Crossbow** and **Iron Bolt**.

**Core Win Conditions:**
- **Arcane Bolt Blaster Machine-Gun:** `Hand Crossbow -> Ironwood Boltcaster -> Titanwood Repeater -> Arcane Bolt Blaster` (`+10 dmg & +10% Crit` per Bolt shot), fed by **Soulpiercer** (`Razor Bolt + Unholy Skull`, `6 Debuff`, **drains `1 Stamina`**, strips `3 Regen`!), **Flame Bolt**, and **Midori Bolt** (doubles `6 Poison` if it strips **Regen**!).
- **Katana Counter-Crit:** **Astral Reaver** (`Zephyr's Edge + Tainted Soulstone`, triggers attacks when hit, scaling down to every `1` hit!) + **Scroll of Sharp Edges** (`+50% Crit Dmg` every `5s`) + **Astral Gloves** (`+4` Bolt quantity & `-1` Katana hit!).
- **Anti-Heal Lockdown:** **Plague Ichor** + **Midori Smokebomb** (`-1 Regen/s` + `2 Poison/s`) completely shut down **Fern / Pepper / Enoch**.

**Placement & Economy:** **Strict spatial contract:** Starred **Bolts/Darts** MUST touch **Crossbow/Blaster** stars AND sit inside **Shadow Satchel** so ammo never runs dry! **Katanas** MUST sit inside **Radiance Satchel**.

**Counters & Bot Gap:** Weak to high-block **Ronan/Maximus** walls if **Bolt** stars aren't aligned or ammo depletes early. **Bot gap:** Generic `dot_counter` profile does not enforce **Bolt-star-to-Crossbow** geometry or **Shadow vs Radiance Satchel** sorting (and misses new `Nutmeg / Genin / Shinobi Nutmeg` items).

---

### Skara — Kobold Pit Fighter *(Season 6 — Newly Ingested!)*
**→ Takeaway:** Self-**Bleed** bruiser (`26/39` items touch **Bleed**, `19` touch **Crit**); inflict Bleed on **both** players inside **Bloody Backpack**, then cleanse self-Bleed via **Bandage / Wyrmblood Vial** to fuel massive **Burn/Crit/Max-HP-strip** finishers!

**Starting Kit & Stat:** Season 6 hero (no `wiki.gg` hero page; all **39** items now verified from `backpackbrawl.com`). Starts with **Medium Bag**, **Bloody Backpack** (20% on inside hit to inflict `1 Bleed` on **both** players + bonus), **Pugio** (`1 Bleed`), **Bandage** (cleanses `2 Bleed` every `3s`; evolves after cleansing `10 Bleed`!).

**Core Win Conditions:**
- **Gladiator Weapon Fusions (4 Mythics):**
  - **Headliner's Halberd** (`Drakerider's Javelin + Chained Twin Choppers`, `38-52` dmg, `2 Bleed` + `2 Burn` per starred Accessory).
  - **Titlekeeper's Trident** (`Drakerider's Javelin + Living Legend's Longsword`, `-20% Crit Dmg` taken, `2 Bleed + 2 Burn` scaling).
  - **Triple Flourish Flail** (`Main Event Maul + Chained Twin Choppers`, **removes `20 Max HP` on hit** + **steals `3 Empower`** on crit!).
  - **Crowdpleaser's Crusher** (`Living Legend's Longsword + Main Event Maul`, steals `1 Empower` + strips `20 Max HP`).
- **Self-Bleed Payoff:** **Wyrmblood Vial** (`Real Fake Blood + Powdered Dragonbone`, cleanses `15 Bleed`, heals `50`, gains `5 Regen`), **Enhanced Performance Potion** (massive Stamina recovery), **Dragonfang Talisman** (converts every `5 Bleed` into `1 Burn` on both players), **Gladiatrix Girdle**.

**Placement & Economy:** **Never sell `Bandage` early** — it needs `10 Bleed` cleansed inside combat to upgrade! Keep **Weapons** inside **Bloody Backpack** to trigger self-Bleed for **Bandage / Wyrmblood**, and take **Bookie's Coin Purse** (`+4g` safety net on losses) to stabilize.

**Counters & Bot Gap:** Self-Bleed kills Skara fast if **Bandage / Wyrmblood Vial** is missing or enemy stacks extra Bleed (**Sage**, **Ronan**). **Bot gap:** Generic `balanced` profile lacks **Bandage evolution protection**, **Self-Bleed cleanse ratio**, and all 4 Mythic weapon recipes (`catalog_compiled.json` still lacked 8 Skara shapes before today's encyclopedia ingest!).

---

### Tink — Inventions!
**→ Takeaway:** **Parts-to-Gadgets** crafting mastermind (`34/43` items carry stars!); keep **Tools** inside **Parts Satchel** to spawn free **Parts**, then assemble **Mana/Armor/Bomb/Saw** Mythic contraptions!

**Starting Kit & Stat:** Start-of-combat **Regeneration +2**. Starts with **Medium Bag**, **Parts Satchel** (20% on **Tool** hit for `+2 Armor` per **Part** inside + shop trigger), **Spanner** (`+3 Armor` per starred Part, 10% free Part on shop enter), **2x Scrap Metal** (`+7 Armor`).

**Core Win Conditions:**
- **Mythic Contraptions:** **Deathdart Dispenser** (`Elemental Core + Clockwork + Superior Spring`, `40 Armor`, `1 Burn + 1 Slow + 1 Poison` on hit), **Forest Mower** (`Carnage Saw + Barbed Spring + Elemental Core`, `3 Bleed`, strips `3 Buff`, `+3% Crit`), and **Ice Age Boomer** (`Boomer + Frost Bolts`, `51 dmg + 25 Slow + 19 Burn` after `12s`!).
- **Mana/Cleanse Tech Suite:** **Power Vacuum** (`Broom + Arcane Core + Superior Gear`, uses `16 Mana` to **steal `10 Buff`**!), **Mana Recycler** (`Cleansomatic + Arcane Core`, cleanses `4 Debuff` + `1 of each` per `8 Mana`), **Welding Torch** (`5+ Burn` + Armor per Part).
- **Unique Amplifiers:** **Core Reactor** (`3 Regen + 2 Empower + 2 Stamina` every `3.8s`), **Mechanized Armor** (`-4% dmg` per starred Part), **Edge Calibrator** (`+20% Crit` to starred Tools).

**Placement & Economy:** **34 of 43** items have stars! Surround **Spanner**, **Arcane Core** (`+2 Mana` & `+5%` speed per starred Weapon/Pet), **Mechanized Armor**, and **Core Reactor** tightly. Keep **Tools + Parts** inside **Parts Satchel** for free early Armor & Parts generation.

**Counters & Bot Gap:** Weak early combat power (R1–R4) while hoarding **Parts** (`Scrap Metal`, `Gear`, `Spring`, `Clockwork`) for 3-ingredient recipes. **Bot gap:** Generic `builder` profile had **33 Tink items missing abilities** until today's backfill and lacks 3-ingredient recipe lookahead (`Deathdart Dispenser`, `Forest Mower`, `Power Vacuum`).

---

### Zahir — Desert Djinn
**→ Takeaway:** **Time-of-Day**, **Bargain**, and **Charm-Absorb** tempo manipulator; leverage **Bag of Bargains** (`Day = Burn`, `Night = Poison/Slow`), twist **Bargains** into **Sand/Gems**, and accelerate **Dawn/Day** cycles with **Aeonglass / Instant Eternity**!

**Starting Kit & Stat:** Start-of-combat **Regeneration +2**. Starts with **Medium Bag**, **Bag of Bargains** (20% on inside hit for `3 Burn` during Dawn/Day, alternate debuff at Dusk/Night), **Bargain of Meager Sips** (generates **Silver Sand** on shop enter), **Jambiya** (`50%` for `+1 Haste`), **Ginseng Root**.

**Core Win Conditions:**
- **Day vs Night Scimitar Finisher:** Choose **God-King Khopesh** (`Runed Scimitar + Heavenly Skull`, during **Day**: `+50% Crit Chance` + `6 Burn` on hit!) OR **Apophian Saif** (`Runed Scimitar + Serpent's Tongue`, during **Dusk/Night**: `+50%` faster attacks + `3 Slow`!).
- **Time-Warp Dodge Engine:** **Instant Eternity** (`Aeonglass + Speed Essence`, `+4 Dodge` + **shortens Dawn & Day by `1.5s` per starred item** to rush **Dusk/Night** for **Apophian Saif** & **Duneshaper Jazerant**!).
- **Spice/Charm/Scarab Scaling:** **Melange** (`Spice + Golden Gravel + Diamond Dust`, `Luck/Haste` per starred Food/Pet/Ranged), **Emperor Cobra** (`Boomslang + Sun Scarab`, steals Luck/Regen + Poison + Burn), **Canopic Jar** (absorbs **Charms**), **Mysterious Lamp**.

**Placement & Economy:** **Commit to Day OR Night!** Never mix **Instant Eternity** (shortens Day!) with **God-King Khopesh** (wants long Day!) — pair **Instant Eternity** with **Apophian Saif + Duneshaper Jazerant** instead! Keep **Weapons/Pets** inside **Bag of Bargains**.

**Counters & Bot Gap:** **Bargains** give opponents small early perks (`Mana`, etc.) if you don't cash in the **Sand/Gem** rewards quickly. **Bot gap:** Generic `balanced` profile had **25 Zahir Bargain items missing** from `wikigg_items.json` and has zero **Day vs Night** anti-synergy guard.

---

## 3. Priority Bot Engineering Roadmap (From This Audit)

**→ Takeaway:** Fixing 4 shared engine gaps upgrades **all 19 heroes** at once before writing 17 individual hero scorers.

**P0 — Add `Maximus` + Merge `official_encyclopedia.json` into `catalog_compiler.py`**
Register **Maximus** in `HERO_PROFILES` and ingest the **202** items from `official_encyclopedia.json` (`Maximus` 41, `Skara` 44, `Zahir` 25, `Mycella` 9, `Sage` 3, `Enoch` 1, `Nymphedora` 1, plus 17 missing shapes) into `catalog_compiled.json`.

**P1 — Generic Mechanic-Rule Primitives in `hero_strategy.py` & `board_optimizer.py`**
Add reusable rules that immediately unlock 10+ heroes:
- **Hero-Bag Contents Constraint:** Tool in **Reinforced Mining Bag** (Dorf), Fish in **Cast Net** (Morrow), Bolt in **Shadow Satchel** / Katana in **Radiance Satchel** (Sage), Tool+Parts in **Parts Satchel** (Tink), Light in **Templar's Backpack** (Maximus).
- **Absorb & Transform Adjacency:** Star **Ingredients** next to **Spore / Apple Fritter / Stew / Walkermelon** (Mycella, Pepper, Zahir) at end of shop.
- **3-Ingredient Recipe Lookahead:** Support 3-to-5-ingredient crafts (**Tink**, **Dorf**, **Buzz**, **Chana**, **Morrow**, **Zahir**).

**P2 — Explicit Hand-Tuned Scorers for Next 4 High-Winrate Heroes**
Prioritize **Maximus** (Season 8 meta), **Chana** (already smoke-tested), **Dorf** (high consistency), and **Skara** (clean Bleed/Crit loop) after Ronan & Enoch.

**P3 — Live Placement Verification**
Run a 2-match **Ronan** or **Chana** verification pass with today's placement fixes (bbox pivot, thin-art occupancy union, pocket-matched bag rotation, exact target-cell & 1x1 knock-out rejection) to confirm zero misplaced knocks and higher craft completion (`Spiked Shield`, `Jagged Blade`, `Fanged Blade`).

---

## Sources
- [official_encyclopedia.json](file:///C:/Users/nicol/GitHub/backpack-brawl-bot/data/official_encyclopedia.json) (19 heroes, 1,144 items — fetched `2026-12-05`)
- [wikigg_heroes.json](file:///C:/Users/nicol/GitHub/backpack-brawl-bot/data/wikigg_heroes.json) (17 wiki.gg heroes, 50 boons, 96 absorb effects, 28 Hob Gang heists)
- [wikigg_items.json](file:///C:/Users/nicol/GitHub/backpack-brawl-bot/data/wikigg_items.json) (942 items — all 94 missing shapes & 97 missing abilities backfilled `2026-12-05`)
- [wikigg_recipes.json](file:///C:/Users/nicol/GitHub/backpack-brawl-bot/data/wikigg_recipes.json) (470 deduplicated recipes)
- [hero_strategy.py](file:///C:/Users/nicol/GitHub/backpack-brawl-bot/src/backpack_brawl_bot/solver/hero_strategy.py)
- https://backpackbrawl.wiki.gg/
- https://www.backpackbrawl.com/heroes/
