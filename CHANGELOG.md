# Changelog

All notable changes to `backpack-brawl-bot` follow [Semantic Versioning](https://semver.org/).

## Versioning Policy

- **`0.9.x`** — Active Ronan ranked 15-trophy tuning, vision/repacking refinements, and live-run fixes (replaces legacy ad-hoc `vNN` run numbers).
- **`1.0.0`** — First verified 15-trophy Ranked Victory milestone (Ronan) + clean multi-hero baseline.
- **`1.x.0`** — New hero support and hero-specific strategies (`Enoch`, `Chana`, `Nymphedora`, etc.) or major vision/solver capabilities.
- **`1.x.y`** — Patch fixes, calibration updates, and reassessment tuning per hero.

Single source of truth: `src/backpack_brawl_bot/__init__.py` (`__version__`), consumed dynamically by `pyproject.toml` (`hatchling`), `bbb version` / `bbb --version` / `bbb doctor`, live JSONL `live_start` logs, and `reassessment_report.json`.

---

## [0.9.45] - 2026-12-03

### Fixed
- **Late-Board Phase 2b Protection & Zero-Loss Slide Guard (`automation/storage_ops.py`):** Restricted Phase 2b CP-SAT sliding on heavily populated boards (`>=32` occupied cells) to `>=3`-cell carry items only (preventing `1x2` Storage filler from triggering slides that displaced `Battle Axe` + `Banana` on M2 R16 and crashed DPS `49.5 -> 18.7`), capped `_repack_board_for_dims` to `max_moves=2`, and tightened per-slide guard to `occ_after_mv < occ_before_mv` (0 cells lost).
- **SwiftShader Board-Scan Cell Budget (`automation/shop_ops.py`, `actions.py`):** Scaled `_sell_untracked_weak_board_cell` `scan_deadline` directly from live `_screencap_s` (`min(30s, target_cells * (_screencap_s + 0.6s))`) so cramped `48/48` boards actually inspect 5–6 cells instead of timing out after 2 cells (`s=0`), and enabled `late_rich_board_purge` whenever `weapons_bought == 0` at `R6+` with `<=5` empty cells.
- **Instant 90° Storage-Bounce Retry (`automation/bag_ops.py`):** When a newly purchased non-square item (`1x3` `Jagged Blade`, `1x4` `Tournament Lance`, `1x2` `Wooden Sword`) bounces into Storage on attempt #1 (`after_gold < before_gold`) and a perpendicular `alt_rot` target exists, immediately retry seating it from Storage rotated 90° once before deferring.

## [0.9.44] - 2026-12-03

### Fixed
- **Endgame Carry Upgrade Unlock & Rescued Sustain Sync (`solver/ronan_strategy.py`, `automation/actions.py`):** Synced rescued stamina-sustain buys (`banana`, `stamina_sack`, `tenacity_potion`, `wrath_potion`) from `_match_buy_counts` into `board_item_ids`, added Mythic/Legendary carry weapons (`Soulstealer`, `Frost Cleaver`, `Polyphemus' Bane`, etc.) to `_ronan_carry_names`, and exempted R8+ Legendary/Mythic or Rare/Epic+ upgrades over cheap early weapons (`Fanged Axe`, `Jagged Blade`, starters) from the hard `-14.0 stamina_overdraft` block when `sustain_count >= 1` and `weapons_count <= 3` (fixing M2 R11–R12 rejecting `Tournament Lance` & `Soulstealer` with `31g` unspent and `OoS=0`).
- **Phase 2b Zero-Dump Seat Guard (`automation/storage_ops.py`):** Added `occ_post_seat < occ_pre_seat` revert-to-Storage + immediate Phase 2b abort inside `cpsat_live_repack_seat`, preventing mis-sized/bag Storage blobs from displacing 4–9 board items (M1 R12 `occ 34 -> 25`, `stg 4 -> 7`).
- **Cramped-Board Relic Cactus Purge (`automation/shop_ops.py`, `actions.py`):** Enabled evicting plain `cactus` (preserving `cactrio`) starting at `R7+` for Rare+ offers and widened `late_rich_board_purge` on cramped R8+ boards (`<=3` empty cells, `>=12g`) to `max_inspect=10` / `12s * lat_scale` so 10 relic-spawned Cacti can no longer lock `48/48` boards against `Knight's Aegis`.

## [0.9.43] - 2026-12-03

### Fixed
- **Sub-Screen Deadlock Escape & Daily Revenue Latency Scaling (`automation/runner.py`, `daily_revenue.py`):** Prevented `loop_limit` deadlock when stranded on the `Chests` / Daily Revenue sub-screens (`Bronze Victory Chest` + greyed-out `67/100 Claim!` looped 45×): added explicit `subscreen_back` escape (`# 0a`), excluded `victory chest`/`bonus chest` from `is_pb_overlay` and `idle_polls >= 8` suppression, skipped `play_ranked` tap when `daily_revenue` returns `returned_home=False`, added a 3-tap repeat `ocr_tap:...` deadlock breaker, and scaled `collect_daily_revenue` total/per-surface deadlines by live screencap latency (`dr_scale = clamp(1.0..2.2, _sc_dur / 1.2)`).

## [0.9.42] - 2026-12-03

### Fixed
- **Adaptive Screencap-Latency Budget Scaling (`automation/actions.py`, `shop_ops.py`, `runner.py`):** Measured live screencap latency (`_screencap_s` EMA -> `_latency_scale = clamp(1.0..2.0, _screencap_s / 1.2)`) and scaled shop turn, pre/post-rescue, declutter, board-carve, and confirmation budgets (plus `round_watchdog` floor `175s -> 270s`). Prevents headless `-gpu swiftshader_indirect` (`~4.1s` screencaps vs `~0.45s` on RTX 3080 `-gpu host`) from starving shop turns after 1 reroll with `36.2g` unspent (`89% >=10g`).

## [0.9.41] - 2026-12-03

### Fixed
- **Bag-Safe Hybrid HSV Storage Vision (`automation/storage_vision.py`):** Run `_detect_hsv_storage_bags` BEFORE `_detect_hsv_storage_items` during hybrid OBB+HSV augmentation so OBB-missed Storage bags (e.g. `Bolstering Bag` on M1 R16) are tagged `is_likely_bag=True` and never dragged onto occupied board items as non-bag items (preventing `-96g` board unseating).
- **Phase 2b CP-SAT Repack Cascade Guard (`automation/storage_ops.py`, `actions.py`):** Capped Phase 2b to `2` rounds, aborted immediately if any CP-SAT slide drops occupied cells (`occ_after < occ_pre - 1`) to stop cascading 4–9 item Storage dumps (`T11`, `T16`, `T32`), and skipped final `_rescue_storage_sweep` on live turns when Storage is already empty.

## [0.9.40] - 2026-12-03

### Fixed
- **Hotfix `ItemDef` Weapon Tag Check (`automation/actions.py`):** Fixed `ci.category == "weapon"` -> `"weapon" in ci.tags` in the `v0.9.39` non-starter stamina-weapon floor (`AttributeError` on first shop turn).

## [0.9.39] - 2026-12-03

### Fixed
- **Stamina Starvation & Dagger Flood (`solver/hero_policy.py`, `solver/ronan_strategy.py`, `automation/actions.py`):** Added permanent cap `"dagger": 2` to prevent 5-dagger boards (`OoS 21` in M1 R13), floored `weapons_count` with permanent non-starter stamina weapon buys this match (`eff_weapons_r`) so tracker drift can never stack 3 heavy stamina weapons with `0` Bananas (`OoS 14` in M2 R10), boosted `Banana`/stamina sustain to `+30` when `sustain_count == 0` (`R4+` or `>=2` weapons), and gated starter-weapon overdraft exception on `sustain_count >= 1 or round_num <= 5`.

## [0.9.38] - 2026-12-03

### Fixed
- **Pre-Rescue Storage Junk Purge & R6+ 2×2 Shield Pocket Declutter (`automation/actions.py`, `solver/hero_policy.py`, `automation/shop_ops.py`):** Added R4+ pre-rescue Storage junk selling (`len(blobs) >= 3`) so relic-spawned `Rock`/`Ore`/`Coal`/`Feather`/`Cactus` clutter is converted to gold BEFORE `_rescue_storage_sweep` drags it onto empty board cells; expanded proactive pre-shop 2×2 pocket declutter from `R9+/20g` down to `R6+/8g` (evicting up to 3 junk items on R9+); added `ore`/`wing`/`winged`/`pebble`/`lava rock` to junk lists and protected `wooden buckler` from R10+ clutter carving to fix `64%` zero-block losses (`ronan_m2_r15_end_board.jpg`).

## [0.9.37] - 2026-12-03

### Fixed
- **Paused-Battle Tooltip Auto-Dismiss & Watchdog Floor (`automation/runner.py`):** Added static-frame detection during `ScreenState.BATTLE` (2 identical polls -> tap safe margin `(0.04, 0.14)`) to automatically dismiss accidental battle item tooltips that pause the fight (`watchdog_m1_r9.jpg`), and raised `round_watchdog` floor from `115s` to `175s` so `90s` rich shop turns + `24s` Storage rescue + long battles never false-trigger the watchdog.

## [0.9.36] - 2026-12-03

### Fixed
- **Carry-Weapon Upgrade Over Starter Weapons (`solver/ronan_strategy.py`):** Stopped hard-rejecting Tier-S carry weapons (`Hooked Blade`, `Fanged Axe`, etc.) via `-14.0` `stamina_overdraft` when the board is at `<=2` weapons and still holding a disposable starter weapon (`wooden_sword`, `training_blade`, `broadsword`), preventing M2 R5 skips of 3g `Hooked Blade` and 4g `Fanged Axe`.
- **Rich Late-Game Shop Budget & High-Priority Grace (`automation/actions.py`):** Raised rich shop budget (`72s -> 90s` at `>=30g`, `60s -> 68s` at `>=20g`, `44s -> 48s` base) and granted `+12s` carve/repack grace for `>= +60` carry weapons so late-reroll upgrades like `+128.8` `Jagged Blade` are never abandoned with `45g` unspent.

## [0.9.35] - 2026-12-03

### Fixed
- **Permanent Early-Clutter Caps for Ronan (`solver/hero_policy.py`):** Added `banana`, `lucky_clover`, `wooden_buckler`, and `cactus` to `_RONAN_PERMANENT_CAPS` so tracker drift can no longer cause buying 3× Bananas (9 cells), 4× Lucky Clovers, or R11 Wooden Bucklers that choked carry weapon slots (`ronan_m2_r16_end_board.jpg`).
- **Round 10+ Carry-Weapon Room Carving (`automation/shop_ops.py`):** Extended R10+ visual room carving (for `rare`/`epic`/`legendary`/`mythic` offers) to allow replacing `wooden buckler`, `lucky clover`, `quiver`, `leather boots`, `healing herb`, `orange`, and `mushroom` clutter so `+90..+100` carry weapons (`Jagged Blade`, `Hooked Blade`, `Fanged Axe`) seat directly on the board.

## [0.9.34] - 2026-12-03

### Fixed
- **Hybrid OBB + HSV Storage Detection (`automation/storage_vision.py`):** Stopped returning early on non-empty YOLO-OBB Storage detections; now augments OBB results with uncovered HSV item blobs and extends HSV size estimation up to `4` cells (verified live on `ronan_m2_mid_shop.jpg`: previously invisible `4x1` `Tournament Lance` now detected cleanly at `(413, 2305)` alongside OBB `Banana` and `Cactus`).
- **Storage Rescue Leak (`automation/storage_ops.py`, `actions.py`):** Added 90° perpendicular rotation retry in Phase 2b CP-SAT seating when a non-square Storage item's first drop doesn't seat, raised Phase 2 attempt cap (`16 -> 22`, `max_moves 10 -> 12`), and expanded final Storage rescue budget (`24s` for `>=2` blobs) to eliminate wasted Storage turns and `-26.5g` board value deficits.

## [0.9.33] - 2026-12-03

### Fixed
- **Bag Placement Timeout Eliminated (`automation/bag_ops.py`, `actions.py`):** Capped `_try_place_bag` to `max_attempts=4` with `deadline_ts` guard (fixing 15–29s shop stalls on `Leather Belt` / `Bolstering Bag` that caused 3 of 4 rich 0-buy turns in `v0.9.32`), recomputed rotated `dy_off`, and returned the updated frame when a bag leaves the shop into Storage so gold & rescue stay synced.
- **Late-Game Carry Weapon Carve Unblocked (`automation/shop_ops.py`, `actions.py`):** Allowed plain common `Dagger` (R8+) and starter `Broadsword` (R9+, when `>=2` stamina weapons exist) past the weapon carve guard so Ronan can carve pockets for `+75..+122` carry weapons (`Bloodletter`, `Jagged Blade`, `Fanged Axe`) instead of fighting R12 with 4 tiny daggers; capped carve tooltip scans to `4–5` cells to prevent 24s shop stalls.

## [0.9.32] - 2026-12-02

### Fixed
- **Merge Madness Persistent Tier Templates & Floating-Text Immunity:** Added on-disk tier template persistence (`data/mm_tier_templates/tier_NN.png`, seeded with verified `T1`–`T10` live crops and auto-saving `T11+` on verified merges) so resumed/continued runs immediately read exact true tiers on move 1; tightened bottom cell crop (`0.24`) to exclude floating `+8`/`+50` score popups and prevented fallback `read_board` from minting inflated tier IDs (`48/48` exact match across `m320`/`m400`/`m480`).

## [0.9.31] - 2026-12-02

### Fixed
- **Merge Madness Tile Recognition (16/16 exact accuracy):** Replaced raw-patch HSV/L1 signature (where identical tan/grey cell backgrounds caused T1–T4 to collide at `0.90–0.94` similarity) with a foreground-masked HSV histogram (`S >= 48 | V < 72`) + zero-mean 24×24 BGR template NCC (`>= 0.970` same-tier vs `<= 0.536` cross-tier, verified 16/16 bijection on live board), plus per-move template cross-verification, `0.24s` animation settle delay, shared reader across runs, and deeper adaptive Expectimax (`depth 3` at `<=5` empties, `depth 4` at `<=2` empties).
- **Merge Madness Zero-Gem Safety (`Well played!` screen):** Hard-blocked `_dismiss_end_overlays` and `start_btn` from ever tapping `Continue 40 [Gems]` (explicitly taps `Cancel` if the `"empty tiles"` modal ever appears, uses bottom-left Back arrow `(0.082, 0.935)` to exit `Well played!` cleanly to Rewards, and restricts run start strictly to centered `Play` / `Play 1` / `Play Free` / bare `Continue` on the Rewards page).

## [0.9.30] - 2026-12-02

### Added
- **Grandmaster 64-bit Expectimax 2048 Solver (`solver/merge_madness_solver.py`):** Precomputed 65,536-entry 16-bit row lookup tables with nneonneo monotonicity/merge heuristic + transposition caching (`121,368` score / `4096` tile at `4.68 ms/move` in benchmark!) and exact move-transition tile-tier learning (`update_after_swipe`).
- **Autonomous Merge Madness Runner (`automation/merge_madness_runner.py`, `bbb merge-madness`):** Navigates to Merge Madness, plays runs to maximum score, scrolls and claims every unlocked reward through Milestone 15 (`135,000` Emerald Chest), strictly refuses gem purchases if out of Event Tickets, and returns cleanly to Home.

## [0.9.29] - 2026-12-02

### Fixed
- Enabled `Merge Madness` Expectimax 2048 AI play on active/in-progress boards (`Moves:` / `Best score`), calibrated emulator 4x4 board ROI `(0.06, 0.30, 0.94, 0.70)`, and added clean 2-step bottom-left Back arrow `(0.075, 0.940)` exit from Event sub-screens back to the `Events` tab / Home.

## [0.9.28] - 2026-12-02

### Fixed
- Fixed Wild Garden / Flower Market 2-step Home exit in `_return_to_home_screen` (`rewards.py`) using verified emulator bottom-left Home house `(0.088, 0.960)` across attempts 0–1 (verified live after `v0.9.27` claimed `+10 Gems` on Store), recognized Home `Continue` + `Daily Boost` cleanly in `_is_on_home_screen`, and prevented Home trophy bars (`Jothellheim 3838/4800`) from being parsed as active quests in `parse_active_quests`.

## [0.9.27] - 2026-12-02

### Added
- **Daily Revenue Engine (`automation/daily_revenue.py`, `automation/revenue_ledger.py`, `bbb earn`):** Trained on all 73 Backpack Brawl 8.0.1 screenshots across Chests (`Open`/`Open x50` + Bonus Chest `Claim!`), Endless Riches (free chain stopping strictly before `$X.XX` paywalls), Quests (Weekly/Daily reward chests + active quest parsing), Yule Market & Advent Calendar (glowing day-tile detection), Store (`Free Gift` 10 Gems + 1300 Coins + coin-only `Daily Deals` & Ad-Free `3/3` refresh), Wild Garden (`Harvest All`, seed planting, `Visitors` `Give`, `Flower Market` free `Claim!`), Collection -> Relics Mining (`x10`/`x25`/`MAX`, 4x3 stones, 250-stone bonus), and Events (Free Event Ticket x1 + `Merge Madness` Expectimax 2048 solver).
- **Expectimax 2048 Solver (`solver/merge_madness_solver.py`):** Theme-agnostic 4x4 HSV board reader + snake-corner expectimax AI for `Merge Madness` (`Play Free!`).
- **Quest-Aware Ranked Ladder Scheduler (`solver/ladder_scheduler.py`, `--hero auto`):** Ranks owned heroes by combined ladder climb power and active quest synergy (`data/unlocked_heroes.json` + parsed `Quests`).
- **Official 8.0.1 Mechanics & Revenue Playbook (`docs/game_details_8_0_1.md`):** Documented all 5 `Game Details` screens and zero-spend revenue surface rules; integrated `--daily-revenue` between ranked matches in `runner.py`.

### Fixed
- Allowed earned multi-chest buttons (`Open x50`, `Open x3`) in `rewards.py` while keeping paid `Open 50` gem buttons strictly rejected, and added Wild Garden / Yule bottom-left Home exit `(0.052, 0.960)` to prevent `Garden Level` exit loops.

## [0.9.26] - 2026-12-02

### Added
- **Game Boy TEACH panel** (`api/live_feed.py`, new `automation/user_feedback.py`): `TEACH` button opens NOTE / BAD / AVOID / PREFER / RULE input; `POST /api/feedback` appends to `runs/user_feedback.jsonl` tagged with the live match/round + last thought; `GET /api/feedback` lists entries and active steering.
- Live AVOID (`-25`, hard) / PREFER (`+15`) item steering applied by the shop scorer on the next shop turn (mtime-cached, no restart needed); `clear` removes a directive.
- Reassessment reports now print "Nick's input" (all TEACH entries since the previous run started) and put "Review N TEACH notes" at the top of recommended fixes.
- **Settled end-of-fight archive** (`vision/battle_log.py::capture_settled_end_board`, `runner.py::_archive_fight_end`): every round waits 2.5s after the Victory/Defeat banner, saves full-res `*_end_overlay.jpg`, taps the eye icon to hide the overlay, saves `*_end_board.jpg` (both final boards, no item grow/pulse effects), and restores the overlay; disable the eye peek with `BBB_END_BOARD_EYE=0`.
- Per-round `fight_end_snapshot` JSONL event (tracked board items + origins/rotations, gold, lives, screenshot paths) and opponent Fight Statistics tab (`*_battle_log_opp.jpg`) saved every round, not only on match end.

## [0.9.25] - 2026-12-02

### Fixed
- Added post-carve OR-Tools CP-SAT repacking in `actions.py` immediately after `_sell_untracked_weak_board_cell` frees enough scattered empty cells for a multi-cell upgrade (e.g., `Jagged Blade (+93.0)` on R11), and widened board junk scanning (`max_inspect=8` when `gold >= 20` or `score >= 40`).
- Expanded `_RONAN_JUNK_BOARD` in `hero_policy.py` (`watermelon`, `fence`, `spiked fence`, `soul`, `ghost`, `bite trap`, `discordant harp`, `ancient vessel`, `emerald scarab`, `serpent's tongue`, `treasure chest`, `donut`, `carrot`, `potato`, `stinkbug`, `wild rose`) so free Relic/Boon board clutter (`Watermelon` 2x2!) gets carved cleanly instead of stranding `67g` unspent.
- Added clamped-dimension fallback in `_rescue_storage_sweep` (`storage_ops.py`) so touching sprites in a crowded Storage tray (`st >= 2`, merged bbox >2x2) still get rescued onto open board cells (`wasted=6` fix).

## [0.9.24] - 2026-12-02

### Fixed
- Removed non-stamina `leather_boots` / `steadfast_boots` from Ronan `sustain_count`, tightened `is_carry_weapon` & `wants_endgame_swap` so Ronan never stacks 4-5 stamina weapons at `2.0x` stamina overdraft (`avg_OoS` spiked to `7.4` / `OoS 34` in `v0.9.23`), and added a hard `stamina_overdraft` guard when `stam_delta <= -8.0` without a 1-step craft recipe.
- Hard-rejected late `Treasure Chest` / `Piggybank` / `Golden Egg` (`R6+`, `-18.0`) and added off-class Mythic/Legendary clutter (`Bite Trap`, `Discordant Harp`, `Ancient Vessel`, `Emerald Scarab`, `Serpent's Tongue`) to `_RONAN_AVOID_ALWAYS` so Ronan saves late pockets for carry weapons & armor and banishes off-class high-rarity pools.
- Raised Ronan's late tight-board `min_buy_score` (`12.0` at `R10+` with `<=4` empty cells) and added a stuck-gold Reroll modal-recovery guard in `actions.py` when tapping Reroll does not deduct gold (`15g -> 15g`).

## [0.9.23] - 2026-12-02

### Fixed
- Fixed Pydantic `ValidationError` crash on live `execute_turn` (`LIVE_BYPASSED` `PlacementSolution` in `actions.py` introduced in `v0.9.21`): supplied required `unplaced_instance_ids` and typed `craft_pairs` as `list[tuple[str, str]]` (`(ing_a, ing_b)`).

## [0.9.22] - 2026-12-02

### Fixed
- Synced `self._tracker.placed_items` origins and rotations immediately after every CP-SAT live board slide in `_repack_board_for_dims` (`storage_ops.py`) so moved carry weapons, shields, and sustain items are not deleted on the next turn's `reconcile_observation` (fixes tracker weapon-count collapse and late OoS over-buying).
- Added a zero-offer modal-recovery guard before rerolling in `actions.py` so open Relic/Boon overlays never trigger 5 blind rerolls with 0 visible shop offers and unchanged gold.
- Narrowed `need_weapons_first(-14)` in `ronan_strategy.py` to exempt `tier_s` items (`Gloves of Power`, `Lucky Clover`, `Speed Essence`, `Banana`) and chest armor (`Platemail`, `Plate Armor`, `Scalemail`, `Chainmail`, `Leather Armor`, `Thornwall`) while still suppressing non-essential accessories when `weapons_count < 2`.

## [0.9.20] - 2026-12-02

### Fixed
- Guaranteed claiming **both** free extra hearts (`Uses: 2/2` and `1/2`) across every post-battle branch (`POST_BATTLE`, `MATCH_END`, and `UNKNOWN`) as soon as the first heart is lost: replaced boolean `used_extra_heart_this_battle` with `extra_heart_taps_this_battle < 2` (so multi-heart deficits or `0`-heart `Finish` screens claim both free hearts before advancing), added the extra-heart revive guard to `ScreenState.MATCH_END`, widened `_GET_HEART_RE` for `1`/`l`/`I` OCR glyphs, and added `HEART` events to `ThoughtFeed`.

## [0.9.19] - 2026-12-02

### Fixed
- Added weapon-first discipline (`need_weapons_first(-14)` at `R4+` when `weapons_count < 2`) and capped Shields at `2` (`enough_shields(-12)`) + `ethereal_cloak` at `1` so Ronan stops filling his entire board with 3-4 Shields & 2 Ethereal Cloaks (`1,227` defense / `0` weapons in `v0.9.18` M2) and saves gold/pockets for carry weapons.
- Added perpendicular 90-degree orientation retry in `_try_place_item` (`bag_ops.py`) for single-target CP-SAT pockets on non-square carry weapons (`Tournament Lance`, `Jagged Blade`, `Hooked Blade`) when the shop sprite's default orientation differs by 90 degrees from catalog geometry.
- Added `woodsman_s_axe` / `woodsmans_axe` (`2x2`) to `_LIVE_FOOTPRINT_OVERRIDES` in `board_geometry.py`.

## [0.9.18] - 2026-12-02

### Fixed
- Set `saw_battle_this_round = True` on `POST_BATTLE`, post-battle `Fight statistics` overlays (`is_pb_overlay`), and `ocr_tap:Next fight` in `runner.py` so fast battles that finish without landing on a `ScreenState.BATTLE` poll still reset `round_start_ts` and `consecutive_shop_turns` cleanly on the next `SHOP` turn (fixing false `watchdog_m1_r11.jpg` at `192.5s`).

## [0.9.17] - 2026-12-02

### Fixed
- Unlocked mid-to-late-game carry weapon DPS (solving `0.0` avg OoS / `16` DPS bottleneck in `v0.9.16`):
  - Counted `Leather Boots` and `Steadfast Boots` (`+1` stamina every `4.1s`) in `sustain_count` so Ronan's weapon cap accurately reflects his actual stamina regen.
  - Allowed `rare+` carry weapons (`Jagged Blade`, `Hooked Blade`, `Tournament Lance`, `Iron Sword`, etc.) to swap over starter weapons (`Wooden Sword`, `Training Blade`) starting at `R5+` instead of being hard-rejected by `stamina_cap(3/3)`.
  - Removed `+completes_recipe(+24)` from starter weapons (`wooden_sword`, `training_blade`, `wooden_club`) from `R1+` and added `+12` `early_carry_weapon` so `Fanged Axe` always outbids a duplicate `Wooden Sword` on R1.
  - Forced `stamina_cost = 0.0` on `Dagger` so OCR stamina misreads never trigger `stamina_cap` on 0-stamina daggers.
  - Blocked `"unknown"` shop labels from buying and tightened Storage-capture fallback (`cur_st_blobs < 2` and `empty_cells >= 2 or gold >= 16`).

## [0.9.16] - 2026-12-02

### Fixed
- Enforced strict junk-name allowlist in `_sell_storage_sweep` (`storage_ops.py`) so partial/unknown Storage tooltip OCR reads (`"Unknown"` / `"Damage"`) can NEVER sell carry gear (`Knight's Aegis`, `Jagged Blade`, `Hooked Blade`, `Platemail`, `Leather Boots`) out of Storage, and protected Storage bags whenever `unlocked_cells < 48`.
- Expanded `_ui_noise` in `actions.py` (`reduce`, `taken by`, `by 20%`, `by 30%`, `chance`, `duration`) to prevent buying partial tooltip stat lines like `"Reducetaken by 20%"`.

## [0.9.15] - 2026-12-02

### Fixed
- Added multi-tap chest-opening card-reveal handler in `collect_home_rewards` (taps center-lower `(0.50, 0.72)` after clicking `Open` until `'Chests'` or Home reappears) so chest reveals no longer consume `_return_to_home_screen`'s exit budget and all remaining badged Home pages (`trophy_scroll`, `season_pass`, `quests`, `milestone_tree`, `store_free`, `guilds`) get swept cleanly.

## [0.9.14] - 2026-12-02

### Fixed
- Added HSV saturation check (`_is_button_visually_disabled`, `mean_sat < 42`) to `find_safe_reward_claim_button` so disabled grey buttons (like `Bonus Chest` `'Claim!'` at `19/100`) are skipped immediately without wasting taps.
- Added Backpack Brawl's actual bottom-left Back arrow (`0.088, 0.960`) as the primary modal exit in `_return_to_home_screen`, prioritized `'Open'` ahead of `'Free'` on earned pages so the Chests bottom shelf `'Free'` tab isn't tapped instead of green `'Open'`, and added automatic `xN` chest-shelf tab switching (`_find_unopened_chest_tab`) for backlogged Victory Chests (`x77`, `x9`).

## [0.9.13] - 2026-12-02

### Fixed
- Eliminated `50/50` full-board rich-turn stalls (`42g-63g` unspent with 8 Cacti on board): `_sell_untracked_weak_board_cell` now skips tracked protected cells (`Boots`/`Shields`/`Armor`/`Bananas`/`Carry Weapons`) before sampling and extends `scan_deadline` to `6.5s` (`max_inspect>=6`) so board purges immediately find Cacti/Starters instead of timing out after 3 bottom-row taps.
- Increased rich-turn `turn_budget_s` (`56s/50s/38s` -> `72s/60s/44s`) and `purge_dl` (`5.5s` -> `8.5s`) so `40g+` late-game shops actually execute 5-7 rerolls instead of stopping after 2 rerolls.
- Extended Storage-capture fallback (`cur_st_blobs < 3`) to `+30+` Epic/Legendary/Mythic Armor & Shields (`Platemail`, `Scalemail`, `Thornwall`, `Knight's Aegis`, `Unbreakable Wall`) alongside carry weapons.
- Blocked off-class late-game filler (`Frost Emblem`, `Pitahaya`, and orphan `Amethyst Pendant` without `Fine Sword`).

## [0.9.12] - 2026-12-02

### Fixed
- Added a live frame-diff dead-tap guard (`_mean_frame_diff` + `skip_coords`) to `collect_home_rewards` so unresponsive `'Claim!'` labels (e.g., `(558, 371)` looping `8x` on `chests` in `v0.9.9`/`v0.9.10`) are skipped immediately instead of blocking pages 2-8.
- Added `BoardRecognizer.classify_screen == ScreenState.HOME` fallback and card-top-right `X` close (`0.905, 0.145`) to `_return_to_home_screen` (fixing `returned_home=False` after `chests`) and raised default sweep budget to `75s`.

## [0.9.11] - 2026-12-02

### Fixed
- Locked Game Boy Live Thought Feed PWA (`api/live_feed.py`) to exact `100dvh` full-viewport flex layout so the entire DMG shell + speaker grille fit cleanly on mobile screens with only the inner LCD thought feed scrolling.
- Compacted mobile chrome into single rows (1-row top bar, 4-column single-row KPI strip, 5-button single-row filter bar), fixed stretched tag badge width inside thought rows (`.row-head` flex layout), populated `BOARD` KPI from `unlocked_cells` (`39C`), and bumped Service Worker cache to `bbb-gb-pwa-v2`.

## [0.9.10] - 2026-12-02

### Fixed
- Fixed bag-then-item shop ordering & slot retry bug discovered via `live_thoughts.jsonl`: always prioritize affordable bags ahead of big items whenever `< 6` empty cells remain, and clear non-bought `tried_slots` after placing a bag so skipped high-value items in the same shop (`Knight's Aegis`, `Berserker Helmet`, `Jagged Blade`, `Fanged Axe`) immediately re-evaluate and seat into the brand-new cells.
- Protected Ronan's last stamina weapon in `_sell_untracked_weak_board_cell` regardless of tooltip OCR `category` (preventing `Wooden Sword` from being sold when partial OCR returned `category="accessory"` and leaving Ronan with 0 stamina weapons on R12).
- Added Storage-capture fallback for `+40+` carry weapons (`Bloodletter`, `Fanged Axe`, `Tournament Lance`, `Jagged Blade`) when Storage has `< 3` blobs so end-of-turn CP-SAT repacking seats them instead of abandoning Legendary weapons on reroll; lowered `cactus` cap to `2` and added `+15` `starved_for_carry_weapon` boost when `weapons_count < 2`.

## [0.9.9] - 2026-12-02

### Added
- Automated zero-spend Home-screen rewards collector (`automation/rewards.py`): detects red `!` notification badges on Chests, Trophy Scroll, Season Pass, Quests, Milestone Tree, Store (Daily Free), Guilds, and Events, claims free/earned gems, chests, and coins, and safely returns to the Home Battle screen.
- Strict zero-spend guard (`find_safe_reward_claim_button`): blocks currency symbols (`$`/`€`/`£`), nearby numeric/gem prices, ads, paid pass upgrades, timed right-sidebar offers, Collection coin upgrades, and top HUD `+` icons.
- Enabled automatically on `bbb run --live` (`--collect-rewards/--no-collect-rewards`, default on; sweeps at session start & between matches, never mid-match) plus standalone `bbb collect-rewards --device emulator-5554` CLI command and `REWARD` ThoughtFeed events.

## [0.9.8] - 2026-12-02

### Fixed
- Eliminated early-to-mid stamina starvation (`12-18` OoS in `v0.9.6`): added `Broom` to `_JUNK_ITEMS` (rejected from R1) and aligned `carry_cap` with `weapon_cap` (`2` max stamina weapons at `R1-R4` or when `sustain_count == 0`).
- Turned `orphan_armor_kit` into a hard `-16` early reject whenever no armor/helmet partner is on board or an `Armor Kit` is already seated (preventing 8-cell idle wooden crate clutter).
- Added a `+25s` finished-battle grace window in `runner.py` when `saw_battle_this_round` is true and OCR already shows a completed `Victory!`/`Defeat!`/`Fight statistics` overlay (preventing false watchdogs like `watchdog_m2_r12.jpg` at `168.9s vs 167.1s` during heart animations).

## [0.9.7] - 2026-12-02

### Changed
- Replaced the `donatelli.tech` Live Thought Feed theme in `api/live_feed.py` with a retro **Game Boy DMG-01** LCD interface (`#9BBC0F` / `#8BAC0F` / `#306230` / `#0F380F` dot-matrix screen, DMG shell bezel, glowing red Battery LED, magenta A/B action buttons, and persisted `DMG LCD` / `NIGHT LCD` toggle).

### Added
- Full installable Chrome PWA support on the Live Thought Feed (`GET /manifest.webmanifest`, `GET /sw.js` with SSE bypass, stdlib pixel-art PNG icons `GET /icon-192.png` & `GET /icon-512.png`, `beforeinstallprompt` `INSTALL APP` button, and standalone mobile safe-area layout).

## [0.9.6] - 2026-12-02

### Fixed
- Unlocked Ronan's Legendary/Mythic forge-crafting weapon tree: removed `Iron Bar` / `Steel Bar` from `_JUNK_ITEMS` and added partner-gated forge scoring (`+24` `forge_upgrade_bar` when `Jagged Blade`, `Wooden Sword`, `Leather Armor`, `Heater Shield`, or `Leather Cap` is on board, `-16` if orphan/duplicate), plus `+18` `Whetstone` & `+22` `Knight's Sigil` craft boosts and `iron_bar` adjacency wiring in `_RONAN_CRAFT_PARTNERS`.
- Prevented `stamina_curve` penalties from suppressing carry weapons when Ronan already has `>=2` sustain items (e.g., 2 Bananas + Stamina Sacks) and `<=3` weapons.
- Blocked `"Witd Rose"` OCR typos (and `rose`/`dahlia`/`begonia`/`tulip`/`lavender`) in `_JUNK_ITEMS`, protected `Iron Bar` from accidental R9+ visual sell, lowered post-shop Storage overflow cleanup from `>=6` to `>=4` non-bag items, and expanded final Storage rescue budget to `20s` when `>=3` blobs remain.

## [0.9.5] - 2026-12-02

### Added
- Real-time `ThoughtFeed` emitter (`automation/thought_feed.py`) streaming sub-second bot decisions (`SESSION`, `SCREEN`, `THINK`, `OFFER`, `BUY`, `SKIP`, `BANISH`, `LOCK`, `REROLL`, `REPACK`, `RESCUE`, `BATTLE`, `STATS`, `WATCHDOG`, `REASSESS`) to `runs/live_thoughts.jsonl`, with automatic read fallback for standard `runs/run_*.jsonl` logs.
- **Option 1 (Web SSE Dashboard):** Zero-dependency `ThreadingHTTPServer` + SSE live feed (`api/live_feed.py`, dark-first `donatelli.tech` design system, mobile-friendly filters/KPIs/pause/theme toggle) launched via `bbb watch --web` or `bbb run --web-port 8765`.
- **Option 2 (Terminal Tail):** `bbb watch` CLI command streaming colorized 1-line live bot thoughts directly in PowerShell/terminal (`--tail`, `--tags`, `--no-color`, `--once`, `--file`).

## [0.9.4] - 2026-12-02

### Added
- Rarity-targeted strategic shop banishing (`banish_rarity_rank`, `banish_max_cost_for_rarity`): skips Common/Uncommon items so cheap Banishing Stones are saved to permanently thin tighter **Mythic > Legendary > Epic > Rare** item pools (`Rare <= 2g`, `Epic <= 3g`, `Legendary/Mythic <= 5g`, up to `5` banishes/match).
- Unlocked strategic banishing on rich turns (`gold >= 15`, up to `2` high-rarity banishes/turn at `>=20g`) immediately before rerolls, and decoupled banish eligibility from item purchase price so expensive unwanted Legendaries/Mythics (`12g-15g`) can still be banished cheaply (`1g-5g`).

## [0.9.3] - 2026-12-02

### Fixed
- Eliminated late-game gold hoarding (`88g` unspent / `-73g` board value deficit in `v0.9.2` M2): scaled `score_ronan_offer` cost drag cleanly when rich (`0.35x` at `>=24g`, `0.55x` at `>=16g`/`R10+`) and added `+6` `rich_spend_upgrade` bonus for Rare+ non-junk offers.
- Replaced the narrow 70-word shop tooltip drop filter in `actions.py` with an OCR-noise guard so high-tier Mythic/Legendary/Epic items (`Cleansing Crown`, `Speed Essence`, `Rune of R'lyeh`, `Burning Water`, `Ethereal Cloak`) are no longer silently discarded.
- Changed craftable/upgradeable items in `_ronan_caps` (`wooden_buckler`, `fanged_axe`, `jagged_blade`, `leather_armor`, `banana`, `lucky_clover`) to check live `placed_items` count instead of permanent cumulative match buy counts so crafted-away pieces never lock out upgrades.
- Updated `_LIVE_FOOTPRINT_OVERRIDES` (`wing_clipper` `2x1`, added `bolstered_helmet` `2x2` and `iron_sword`/`fine_sword`/`knight_s_razor` `1x3`) and lowered `late_rich_board_purge` trigger to `>=20g` / `<=5` empty cells.

## [0.9.2] - 2026-12-02

### Added
- Guaranteed post-game Fight Statistics capture (top-right bar-chart button) across all three end-of-battle branches (`POST_BATTLE`, `MATCH_END`, and `UNKNOWN` Victory/Defeat overlays), including saving opponent-tab screenshots (`*_battle_log_opp.jpg`) on final match-ending screens.
- Extended `ReassessmentReport` with per-match final post-game stats (`post_game_matches`), `avg_loss_heal`, `avg_loss_miss_pct`, `avg_loss_buff_delta`, `avg_loss_debuff_delta`, and win-derived `trophies_by_match` / `max_trophies`.

### Fixed
- Stripped legacy `BoardRecognizer` template `placed_items` on live `_reconcile_tracker_state` calls, eliminating phantom `wooden_sword` weapon-count inflation (`wpn=5` locking out shop carry weapons).
- Enforced strict junk-name allowlist in `_sell_untracked_weak_board_cell` (`sell_visual_weak`) so partial tooltip OCR reads (e.g., `"Damage"` / `"Accuracy"` on a `Jagged Blade`) can never accidentally sell carry weapons or armor.
- Added `Throwing Hatchet` to late starter-weapon rejection (`R6+`) and R9+ disposable list.

## [0.9.1] - 2026-12-02

### Added
- Single-source SemVer versioning via `hatchling` dynamic version (`src/backpack_brawl_bot/__init__.py`), `bbb version` / `bbb --version` CLI commands, `bbb doctor` version header, and `bot_version` logging in `run_*.jsonl` and `reassessment_report.json`.
- Exact `1×3`/`3×1`/`2×2`/`2×3` pocket targeting (`_exact_pocket_targets`) and live footprint overrides (`_live_footprint_item_def`) for Ronan gear (`Berserker Helmet`, `Skull Cap`, `Leather Boots`, `Steadfast Boots`, `Jagged Blade`, `Hooked Blade`, `Wing Clipper`, `Champion's Ripper`, `Platemail`).
- OR-Tools CP-SAT live repacker wired directly into the shop buy loop (`_repack_board_for_dims`) plus proactive R9+ rich-turn board declutter.
- Auto-install Backpack Brawl updates via Google Play Store (`8.0.1`), post-battle Board Review back-arrow exit, and paused `0.0x` battle/profile modal dismissal.

### Fixed
- Disabled legacy `BoardItemRecognizer` on live runs to eliminate phantom `wooden_sword`/`fanged_axe` weapon-count inflation (`wpn=5` locking out real carry weapons).
- Raised live unlocked-board mask cap from `48` to `54` cells (`6×9`) so late-game boards never fall back to `10` cells.
- Removed `"belt"` from `_BAG_WORDS` (with cache sanitization on load) so `Leather Belt`/`Vanguard Belt` are never dragged onto locked stone.
- Protected carry blades (`Jagged Blade`, `Hooked Blade`, `Wing Clipper`, etc.) and the last stamina weapon from visual board sells, and synced `PersistentBoardTracker` after visual sells.
- Capped Banishing Stones on rich turns, pruned duplicate Boots/Skull Caps, rejected off-class clutter (`Torch`, `Seeds`, `Jellybeans`, `Pet Collar`, `Teapot`, R6+ starter weapons, R8+ common Daggers), and tuned Ronan stamina/shield priorities (reaching **11 trophies in Emerald**, `78.9` peak DPS, `1,025` peak Armor).

## [0.9.0] - 2026-12-01

### Added
- Trained `YOLO11n-OBB` ONNX detector (`models/bbb_obb.onnx`, `mAP50=0.992`) on 726 wiki.gg sprites for Board + Storage oriented object detection (`~42ms` CPU).
- `OR-Tools CP-SAT` minimum-move live board repacker (`solver/live_repacker.py`).
- Modularized `actions.py` into `board_geometry.py`, `storage_vision.py`, `bag_ops.py`, `storage_ops.py`, and `shop_ops.py`.
- Periodic reassessment checkpoints (`--reassess-every-matches`, `--reassess-every-turns`) and `2×` per-round watchdog.

## [0.1.0] - 2026-11-28

### Added
- Initial MaaFramework + OR-Tools CP-SAT Backpack Brawl automation engine, offline simulator, and Ronan/Enoch strategies.
