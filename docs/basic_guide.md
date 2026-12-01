# Backpack Brawl — Basic Guide Reference

Source: https://backpackbrawl.wiki.gg/wiki/Basic_Guide (rev 9564, captured 2026-11-30)

## Core Mechanics & Crafting

- **Inventory Grid:** **`6×9`** (rows `0..5`, cols `0..8`). Items only activate inside **bags** placed on empty inventory cells.
- **Fighting:** Automatic; both players start simultaneously and the first hero to lose all health loses the round.
- **Crafting:** Touching ingredients **horizontally or vertically** before battle merges them **after** battle (no per-round limit). A **line of light** links active craft pairs. The **Recipe Book** icon appears on an item's tooltip only if it has a recipe.
- **3+ Item Recipes:** Use a **hub layout** — the **first item** in the recipe must touch every other ingredient directly (e.g., `Magic Essence` in the center touching all 4 other pieces for `Infinity Essence`).
- **Crafting Hammer (Player Lvl 18):** Instantly crafts eligible groups **before** the fight. Costs **5g** first use, **+5g** per use (`5 / 10 / 15...`). Icon is **colored** when a craft is ready and **grey** when none is ready.

## Shop Economy & Tools

- **Shop Size:** 5 items per roll.
- **Reroll Costs:**
  - 1st–5th reroll: **1g**
  - 6th–10th reroll: **2g**
  - 11th+ reroll: **3g**
- **Selling:** Drag item to shop -> refunds **50% rounded up**. Most recently sold item can be **bought back** at its sold price.
- **Sales:** **33% off, rounded up**.
- **Reserving:** Locks a shop item across rerolls and rounds; reserved items **cannot go on sale**.
- **Banishing Stone (Player Lvl 12):** Removes an unwanted item from the run's shop pool and immediately replaces it with a fresh offer. Costs **1g**, **+1g** per use (`1 / 2 / 3...`).

## Round Milestones & Post-15

- **Relic (Player Lvl 7, Round 5):** Always **1×1**, pick 1 of **4**; reroll all 4 once for **6g**.
- **Unique (Round 9):** Hero-specific, pick 1 of **2** (**3** choices at Player Lvl 15+); reroll once for **10g**.
- **Opponent Preview (Player Lvl 14):** Shows next opponent's level/rank, total inventory gold value (items + bags), and count of their 2 highest rarities. Gem reroll costs: `1 / 2 / 5 / 10 / 20 / 20 / 80+`.
- **Bonus Rounds (Player Lvl 20, after 15 trophies):** Optional post-15 fights spending **1 heart** per battle (win or lose); each win awards a bonus trophy worth **2 normal trophies**.

## Bot-Relevant Takeaways

- **Grid Calibration:** Board is **`6×9`** (rows `0..5`), not `7×9` — clamping to 6 rows prevents bottom-row `2×2` bag drops into Storage.
- **Free Craft Detector:** Checking whether the **Crafting Hammer** icon is colored vs grey detects ready crafts on-board without OCR.
- **Pool Thinning & Rerolls:** First **5 rerolls** cost **1g**, and early **1g–2g Banishing Stones** remove junk (`Brown Rat`, `Stinkbug`, `Rock`) from the entire run while giving a free replacement offer.
