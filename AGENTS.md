# AGENTS.md: Backpack Brawl Bot operating manual

Read this whole file before you run, edit, or debug the bot. It is the single source of truth for agents.
Last verified: 2026-12-10 against `__version__ = "0.9.45"`. Owner of record: Nick. Maintainer: the highest-tier agent active on this repo (see "Maintaining this file").

## 0. Current status: tablet only, no full match yet

The bot now targets the Galaxy Tab S8+ by default (`config/device.yaml`). The emulator stays halted.

- `emulator-5554`: local save blank since 2026-12-09 and stuck loading, likely Play Integrity (KI-02). Do not run it. Do not try to bypass Play Integrity.
- Tablet: taps verified 2026-12-10 after disabling Samsung Game Booster (KI-13). Display runs at native `1752x2800` / density `340` (`config/calibration_1752x2800.yaml`; Nick 2026-12-14 — do not override to `720x1600`). A full bot match has not completed yet.
- The `BBB Emulator` scheduled task is **disabled** (it re-launched the emulator every 15 minutes and used about 4 CPU cores). Re-enable with `Enable-ScheduledTask -TaskName 'BBB Emulator'` only if you switch back to the emulator.
- The tablet drops off ADB when it sleeps on battery (KI-14). Keep it plugged in.

Update this section the moment the status changes.

## 1. Hard rules

These protect Nick's account and money. Each one exists because it was broken or nearly broken.

1. **Spend zero gems and zero real money.** Baseline is `441` gems on HOME (tablet, 2026-12-10). Check the count before and after every run.
2. **One `bbb.exe` per device.** Before you launch, run `Get-Process bbb` and check for a running `run_all_heroes_campaign.py`. Two agents drove the same emulator on 2026-12-09.
3. **Send no `adb shell input` while `bbb.exe` is running.** Read-only `adb` (screencap, `top`, `cat /proc/loadavg`) is fine.
4. **Resolve Choose Progress by hand with "Get from cloud"** before any bot run on a fresh install, a cleared app, or a new device.
5. **Never clear the game's data** (`pm clear com.rapidfiregames.backpackbrawl`). It can lose the account.
6. **Leave pushes and commits to Nick.** The working tree has 100+ uncommitted changes; that is intentional until he reviews them.
7. **Never pass `--milestone-sms`, `--round-email`, or `--web-port`** to `bbb run` during campaign work.
8. **Keep secrets out of the repo, logs, and the vault.** The Anthropic key lives only in the campaign scratch folder (section 6).
9. **Skip heroes Nick does not own** (Tink and free-rotation heroes). Owned heroes: zahir, pepper, nymphedora, buzz, ronan, mycella, dorf, skara, enoch, chana.
10. **Leave `src/backpack_brawl_bot/solver/macro_director.py` alone** unless it is broken. Another session owns it. Re-read exact lines before editing `shop_ops.py` or `actions.py`, since that session also edits them.

## 2. How a run works

`bbb run --live --device <serial> --hero <hero> --max-matches 1 --max-turns 35` starts `BotRunner` (`automation/runner.py`). Per poll it:

1. Screencaps via MaaFramework (`automation/controller.py`, `MaaAdbController`).
2. Classifies the screen (`vision/recognizer.py`, `classify_screen`): HOME, HERO_SELECT, SHOP, BATTLE, POPUP, UNKNOWN.
3. Routes by screen:
   - **HOME / HERO_SELECT / POPUP / UNKNOWN**: OCR-driven taps in `runner.py` (start ranked, pick hero, dismiss popups, update prompt "Not now", ANR "Wait").
   - **SHOP**: `BackpackShopTurnAction.execute_shop_turn` in `automation/actions.py`. This is where nearly all bugs live.
   - **BATTLE**: waits, then reads Fight Statistics (`vision/battle_log.py`) and records a battle assessment.
4. Writes JSONL telemetry to `runs/run_<timestamp>.jsonl` and live thoughts to `runs/live_thoughts.jsonl`.

### The shop turn, in order

1. Relic / Unique / Boon modal (`shop_ops.py`, `_handle_preturn_relic_or_boon`). Relic/Unique slots are found by sprite detection (`_detect_reward_modal_slots_x`), with static fractions as fallback. MacroDirector may reorder picks.
2. Turn budget: live turns get up to **600 s** (`SHOP_TURN_MAX_S` in `actions.py`, Nick 2026-12-10) and up to 40 shop steps (`SHOP_TURN_MAX_STEPS`). The loop still ends early when `ShopPlanner` says "end shop phase". Live turns reroll up to 10 times (`SHOP_LIVE_MAX_REROLLS`, 15g at most), stopping sooner at the gold floor (4g in rounds 1-2, 6g later). The extra rerolls need room (`board_geometry._has_placement_room`): an empty bag cell, or a 1x2 floor pocket beside the bags for a new bag. The runner's round watchdog is `SHOP_TURN_MAX_S + 180` s, so change them together. CP-SAT gets 6 s on live runs (was 1.5 s). Dry runs keep the old 48 to 90 s budget.
3. Pre-shop storage sweep, purge, and rescue (`storage_ops.py`).
4. Shop passes: read offers (`recognizer.detect_live_shop_offers`, coin OCR plus coin-color check), inspect tooltips (`vision/tooltip.py`), score (`solver/hero_strategy.py` plus `hero_policy.py`), buy bags first (`bag_ops.py`), then items, sell-carve weak cells (`shop_ops._sell_untracked_weak_board_cell`), then reroll.
5. CP-SAT placement (`solver/placement.py`), guarded moves, optional Crafting Hammer, then tap Fight!.
6. If the screen leaves SHOP mid-turn (Defeat!, Victory!, ANR), the turn returns early and skips CP-SAT and Fight!.

### Where things live (only the non-obvious)

- Calibration: `config/calibration_1752x2800.yaml` (native Tab S8+ default, auto-selected by `_resolve_live_calibration`) and `config/calibration_1080x2400.yaml` (9:20 emulator fallback).
- Item catalog: `data/catalog_compiled.json` (`load_compiled_catalog`). Tooltip cache keyed by sprite hash: `data/tooltip_cache.json`.
- Per-hero buy/sell rules: `solver/hero_policy.py`. Per-hero scoring: `solver/hero_strategy.py`.
- Live viewer (when running): http://192.168.1.90:8766/live on the LAN, http://127.0.0.1:8766/live on the PC.

## 3. Devices

| Device | Serial | State |
|---|---|---|
| Galaxy Tab S8+ (SM-X800) | `adb-R52T40JLJJL-HK6B6w._adb-tls-connect._tcp` | Default target. Game loads, taps verified. |
| Android emulator (SwiftShader) | `emulator-5554` | Blank game data, stuck loading. Do not run. |

Which device the bot drives: `--device` flag, else the `BBB_DEVICE` env var, else `config/device.yaml`, else `emulator-5554` (`automation/device_target.py`). Every `bbb` command, the BBB Live Feed task, and the catalog tools use this. The campaign script in section 6 does not: always pass `--device` to it.

Tablet notes:
- Use the mDNS serial above, not `192.168.1.211:<port>`. The port changes every time wireless debugging restarts; the mDNS name does not, and `adb connect <mDNS serial>` re-attaches it.
- `bbb run --live` checks the device first: it re-runs `adb connect` for Wi-Fi serials, disables Samsung Game Booster and its touch lock (KI-13), raises the bot to High CPU priority, and warns about battery power or a display that is not 9:20 portrait. The supervisor never cold-boots the emulator for a real device.
- Display resolution: keep the Tab S8+ at its **native physical resolution** (`1752x2800`, density `340`) paired with `config/calibration_1752x2800.yaml`. Do NOT set `wm size 720x1600` (Nick 2026-12-14). `prepare_physical_device()` automatically runs `wm size reset` / `wm density reset` if a stale lower-resolution override is found.
- Keep it plugged in (`stay_on_while_plugged_in=3` is set), portrait locked, Do Not Disturb on.

Emulator notes:
- Start with `scripts/start_emulator.ps1`. It disables animations and stops background Google apps (Play Store, Photos, Search, Bluetooth) to keep `load_1m` under about 10.
- If live runs log only `no_ocr_text` / UNKNOWN, run `adb shell pm list packages`. "Can't find service: package" means system_server died. Reboot the emulator.
- Restore a removed system app with `adb -s emulator-5554 shell cmd package install-existing <pkg>`.

## 4. Before you run (checklist)

Complete every item; stop at the first one that fails.

1. Section 0 says the bot is not halted, or Nick has said go in this session.
2. No other `bbb.exe` or campaign process is running.
3. The game is open on the target device, past Choose Progress, showing HOME with the gem baseline from rule 1.
4. `adb -s <serial> shell cat /proc/loadavg` shows `load_1m` under 15 (emulator only).
5. `ruff check --no-cache src/ tests/` passes and the tests for files you touched pass.

## 5. Changing code

- Lint with `.\.venv\Scripts\ruff.exe check --no-cache <files>`. Always use `--no-cache`; the ruff cache once panicked.
- Test the files you touched with `.\.venv\Scripts\pytest.exe -q tests/<file>.py`. The full suite takes several minutes.
- Live fixes are tracked as **PMs** (preventive modifications, PM-001 to PM-072). Tag code comments with the PM id, and log new ones in the PM log (section 6).
- Every change to a spend path (buy, reroll, Boon/Relic pick, banish) must fail closed: act on positive evidence (exact OCR token, exact gold delta, exact button match), never on missing evidence.
- Opus 5.5 High adversarial reviews run through the campaign scratch script (section 6). Keep each diff under about 75 KB so nothing is truncated.

## 6. Campaign tooling (outside the repo)

The campaign driver and its records live in an Antigravity conversation folder, not in git (KI-11):
`C:\Users\nicol\.gemini\antigravity\brain\6c25336f-0752-4d5f-872a-6a4d3e592605\scratch\`

| File | Purpose |
|---|---|
| `run_all_heroes_campaign.py` | Runs `bbb run` per hero, up to N attempts, stops a hero at the trophy target |
| `owned_heroes_campaign_state.json` | Per-hero status, best trophies, attempts. Write it as UTF-8 **without BOM** or the script crashes |
| `intervention_reports/intervention_log.md` | Live supervision cycles #1 to #322 |
| `intervention_reports/preventive_modifications.jsonl` | PM log (evidence, fix, verification) |
| `opus_adversarial_reviewer.py`, `opus_spend_ledger.json` | Opus 5.5 High reviewer and spend ledger |
| `.anthropic_config.json` | API key. Expires 2026-12-13. Never print it |

Resume command (only after section 4 passes):
```powershell
Set-Location C:\Users\nicol\GitHub\backpack-brawl-bot
.\.venv\Scripts\python.exe -u <scratch>\run_all_heroes_campaign.py --heroes chana enoch skara ronan mycella buzz dorf --device <serial> --max-attempts-per-hero 3 --target-trophies 10 --max-turns 35 --max-total-matches 35
```
Each attempt takes about 40 to 80 minutes.

### Campaign goal and scoreboard

Goal: at least 10 trophies with every owned hero. Opus budget: 100 USD (about 7.47 USD spent as of 2026-12-10).

| Hero | Best trophies | Status |
|---|---|---|
| zahir | 10 | achieved |
| pepper | 10 | achieved |
| nymphedora | 15 | achieved |
| buzz | 8 | pending (low DPS) |
| ronan | 6 | pending (economy deficit) |
| mycella | 6 | pending (low DPS) |
| chana | 6 | pending, not run on PM-066+ |
| dorf | 4 | pending (low DPS) |
| skara | 2 recorded | pending (A2 reached 5W-3L, then crashed with rc=1, likely a server restart; the 5 was never recorded) |
| enoch | 0 | pending, never run on current code |

## 7. Known issues

Ordered by risk. Reference these ids in addenda and commit messages.

### Critical

- **KI-01 Cloud save overwrite. Fixed 2026-12-10.** `_handle_unknown_screen` in `automation/runner.py` now taps only "Get from cloud". If only "Upload to cloud" is readable it taps nothing and returns `cloud_sync_blocked_needs_human`, and both the UNKNOWN and POPUP-fallback loops then stop the run (`stop_reason="cloud_sync_needs_human"`) so no later fallback tap can land on Upload. Tests: cloud cases in `test_automation.py` and `test_ki01_runner_stops_on_choose_progress_without_get_and_never_taps_upload`. The campaign script does not treat this stop as blocking, so each queued hero spends an attempt stopping at the same prompt. Still resolve Choose Progress by hand on a new device (rule 4).
- **KI-02 Emulator stuck loading.** Likely Play Integrity rejecting the emulator. Do not bypass it. Options: game support with code GASC12, or the real tablet.

### High

- **KI-03 No timeout on MaaFramework calls.** `controller.py` `screencap()` and `click()` call `.wait()` with no deadline. One sell-carve tooltip tap blocked 101 s on 2026-12-08 and burned the whole shop budget.
- **KI-04 Tooltip cache may be poisoned.** `data/tooltip_cache.json` has 10,242 entries and 133 hashes that resolve to "Night Dahlia"; a brown cloak was misread as Night Dahlia from cache. New writes now require a confirmed modal and a known name, but old entries were not purged.
- **KI-05 Stagnating heroes.** dorf, skara, ronan, mycella, buzz cap at 3 to 8 trophies. Main bottlenecks in logs: `low_dps`, `economy_deficit`, `stamina_starvation`. Check `last_bottlenecks` in the campaign state file per hero.
- **KI-06 Play Store updates blocked on the emulator.** `start_emulator.ps1` sets Play Store background appops to `ignore`, so forced game updates (8.0.2) are missed and the bot loops on `loading_wait`. Update the game by hand first.

### Medium

- **KI-07 Turn budget aborts.** Before PM-072, rich turns ended with 22 to 35 gold unspent right after a bag snapped. On 2026-12-10 four of five tablet turns still ended on "Turn time budget reached" (49 to 82 s budgets). Live turns now get up to 600 s; confirm on the next run. Not checked: whether the game itself has a shop timer longer turns could hit.
- **KI-08 Stone/bag mask classifier is brittle.** `recognizer._is_locked_stone_bgr` uses absolute BGR gaps tuned per hero. All 10 owned heroes' round-1 masks have passed, but dimmed frames can flip cells. Opus Round 10 also flagged 4-connectivity in `detect_unlocked_mask`, inner-corner sampling picking up item art, and the removed center-spotlight threshold in `detect_occupied_cells` (W1 to W3, not yet fixed).
  - Open floor fixed 2026-12-10: the live mask used to be trusted only when (2, 4) was bag, so a board with a hole at (2, 4) kept the stale starting-bag cells and the bot dropped items onto open floor. The check now needs any bag cell in rows 1..4, cols 2..6 (`board_tracker.live_mask_has_center`). `BoardRecognizer.detect_open_floor_cells` (empty cell, stone corners and stone centre) also demotes tracked bag cells after 2 sightings in a row. Still open: an item drawn over a bag cell can make that cell read as stone (cell (0, 5) on the 2026-12-10 Skara board), which loses a bag cell but never targets floor.
- **KI-09 Emulator host drift.** PC clock was about 6 minutes off; emulator `auto_time` was set to 0 by hand. Set it back to 1 once the host clock is right. The emulator `/data` partition was near full.
- **KI-10 Template cache never invalidated.** `_screen_gray_half_cache` in `recognizer.py` keeps stale templates if `assets/templates` is reloaded in the same process.

- **KI-13 Samsung Game Booster touch lock.** With `settings secure game_touchscreen_lock=1`, Game Booster draws a dim `TouchProtectionPresenter` overlay that swallows every tap, so the bot loops "tapping Play" on HOME. It re-armed itself after being set to 0, so `prepare_physical_device` now disables the whole app (`pm disable-user --user 0 com.samsung.android.game.gametools`). Undo: `adb shell pm enable com.samsung.android.game.gametools`. Check with `adb shell dumpsys window | grep TouchProtection`.
- **KI-15 PC CPU contention.** Full-frame OCR is the slowest step on HOME (about 1.5 s per read at 720). Measured on 2026-12-10: three elevated `updater` processes use a full core each, and Defender's `MsMpEng` jumps to about 84% of a core while the bot loads files. More ORT threads (8) and the CUDA provider were both slower than 4 CPU threads; do not retry them.
- **KI-14 Tablet drops off ADB on battery.** On 2026-12-10 the tablet (38%, unplugged, 10-minute screen timeout) stopped listening for wireless debugging while still answering ping. Plug it in; if it is gone, wake it and turn Wireless debugging back on in Developer options.

### Process

- **KI-11 Campaign tooling is outside git.** Moving it into `scripts/campaign/` (minus the key) would make it reviewable. Ask Nick first.
- **KI-12 Supervision is down.** The 5-minute intervention-specialist ran on Gemini 4 Hydrogen and hit its quota. Restart it on a model with quota if live runs resume.

## 8. Addenda (how other agents contribute)

Do not edit this file directly unless you are a reviewer (below). Write an addendum instead:

1. Copy `docs/agent_addenda/_TEMPLATE.md` to `docs/agent_addenda/YYYY-MM-DD_<agent>_<slug>.md`.
2. Fill in every field. Cite evidence (log path, seq numbers, screenshot, test output).
3. Leave `Status: proposed`. Do not change AGENTS.md.

A reviewer then accepts, edits, or rejects it. Full process: `docs/agent_addenda/README.md`.

## Maintaining this file

- **Reviewers** (may merge addenda and edit this file): Gemini 4 Neon at Medium effort or higher, or Claude Opus 5.5 or higher. Hydrogen, Flash, Sonnet, and Haiku-class models write addenda only.
- Update section 0, the scoreboard, and the known issues list whenever you learn a fact that changes them. Delete stale lines rather than stacking corrections.
- Bump "Last verified" at the top when you re-check facts against the code.
- Record each merge in the changelog below with the addendum file name.

### Changelog

- 2026-12-10: Antigravity (Claude Opus 5.5): KI-01 hardened with a hard stop on `cloud_sync_needs_human` in both runner loops, plus a runner-level test.
- 2026-12-10: Claude Code (Opus 5.5): bag placement closes holes. `_bag_candidate_plans` trusts the live mask (starting-bag cells are forced only when none read as bag) and ranks spots by 1-cell holes left, then edges shared with bags. A 2-cell bag now fills a (2,4)/(3,4) hole.
- 2026-12-10: Claude Code (Opus 5.5): upgrade swaps (`automation/upgrade_swap.py`): when a good offer has no pocket, the bot removes the board item whose swap raises board EV by >= 5 and whose cells seat the offer; the item goes to Storage if it has a craft partner or is epic+, otherwise it is sold. Live only, up to 3 per turn.
- 2026-12-10: Claude Code (Opus 5.5): live shop turns reroll up to 10 times (`SHOP_LIVE_MAX_REROLLS` in `actions.py`); the gold floor still applies.
- 2026-12-10: Claude Code (Opus 5.5): bot no longer places items on open floor (KI-08 note).
- 2026-12-10: Claude Code (Opus 5.5): live shop turns up to 600 s / 40 steps, round watchdog 780 s, CP-SAT 6 s; reward sweep hard cap 60 s.
- 2026-12-10: Claude Code (Opus 5.5): emulator task disabled, tablet at 720x1600, Game Booster disabled, High priority, KI-15 added.
- 2026-12-10: Claude Code (Opus 5.5): tablet is the default device (`config/device.yaml`, `automation/device_target.py`), KI-01 fixed, KI-13 and KI-14 added, gem baseline 441.
- 2026-12-10: Created by Antigravity (Claude Opus 5.5). Sources: campaign logs, PM-001 to PM-072, Opus reviews R1 to R10, vault entries 2026-12-09 and 2026-12-10.
