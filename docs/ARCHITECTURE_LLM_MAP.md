---
schema: bbb-llm-architecture-map/v1
repo: C:/Users/nicol/GitHub/backpack-brawl-bot
project_workspace: C:/Users/nicol/Projects/Backpack-Brawl-Bot
package: backpack_brawl_bot
version: "0.9.45"
git_head: "a4fe8aa"
working_tree_state: "dirty (uncommitted Season 8 synergy_engine, ability_parser, collection_registry, combat/solver/vision updates)"
verified_at: "2026-12-23"
python_requires: ">=3.11,<3.14"
primary_device:
  model: "Samsung Galaxy Tab S8+ (SM-X800)"
  default_serial: "R52T40JLJJL"
  mdns_fallback: "adb-R52T40JLJJL-HK6B6w._adb-tls-connect._tcp"
  resolution: "1752x2800 (density 340, native 16:10 portrait, height-locked Unity play area)"
  calibration: "config/calibration_1752x2800.yaml"
totals:
  src_modules: 83
  src_loc: 68931
  cli_commands: 25
  data_files: 30
  onnx_models: 3
  asset_files: 2522
  scripts: 31
  test_files: 68
  catalog_items: 1084
  catalog_recipes: 433
  catalog_multi_recipes: 61
  playable_heroes: 19
  owned_heroes: 10
  unlocked_relics: 25
hard_invariants:
  - "ZERO gem spend and ZERO real-money spend across all modes; fail closed on missing evidence."
  - "ONE bbb process per device; NO adb shell input while bbb.exe runs (read-only adb ok)."
  - "NEVER clear app data (pm clear) and NEVER auto-tap 'Upload to cloud' (KI-01 hard-stops)."
  - "NEVER run emulator-5554 (Play Integrity blocked, KI-02) or override Tab S8+ resolution."
  - "NEVER commit/push without explicit user go-ahead; leave solver/macro_director.py untouched unless broken."
  - "Always lint with `--no-cache`: .\\.venv\\Scripts\\ruff.exe check --no-cache <files>"
---

# Backpack Brawl Bot (BBB) — LLM-Optimized Architecture Map & Annotated Guide

> **Parser Directives:** Paths are repo-relative (`C:/Users/nicol/GitHub/backpack-brawl-bot/`). Symbols use `module::Symbol`. Semantic tags: `[HOT_PATH]` live per-turn loop, `[SAFETY_CRITICAL]` spend/account guard, `[MIXIN]` composed into `BackpackShopTurnAction`, `[ML_MODEL]` ONNX/neural inference, `[EXTERNAL_PROC]` subprocess/binary driver, `[PERSISTED]` mutates disk state, `[PURE]` deterministic zero-IO logic.

---

## 1. System Topology & Package Dependency Graph

```mermaid
flowchart TD
    CLI["cli.py (25 bbb commands)"] --> AUTO["automation/ (24 mods, 26.4k LOC)"]
    CLI --> SIM["sim/ (6 mods, 7.0k LOC)"]
    CLI --> SOLV["solver/ (19 mods, 14.4k LOC)"]
    CLI --> SYN["synergy_engine/ (5 mods, 4.1k LOC)"]
    CLI --> API["api/ (3 mods, 1.9k LOC)"]
    CLI --> MOD["models/ (9 mods, 6.5k LOC)"]

    API --> AUTO
    API --> SIM
    API --> SOLV
    API --> MOD

    AUTO --> VIS["vision/ (11 mods, 6.0k LOC)"]
    AUTO --> SOLV
    AUTO --> STATE["state/ (2 mods, 1.2k LOC)"]
    AUTO --> SYN
    AUTO --> SIM
    AUTO --> MOD

    SIM --> SOLV
    SIM --> STATE
    SIM --> VIS
    SIM --> MOD

    SOLV --> SYN
    SOLV --> MOD
    SOLV -.->|"telemetry/feedback helpers"| AUTO
    SOLV -.->|"combat/tooltip eval"| SIM
    SOLV -.->|"tooltip/ocr types"| VIS

    SYN --> MOD
    SYN -.->|"synergy helpers"| SOLV

    VIS --> MOD
    VIS -.->|"device/storage helpers"| AUTO

    STATE --> MOD
    MOD -.->|"post-unlock recalc"| SYN
    MOD -.->|"policy/synergy hooks"| SOLV

    CF["cloudflare/ (Edge Worker)"] <-->|"cloudflared Quick Tunnel"| API
    AUTO <-->|"ADB / MaaFramework / MaaTouch / scrcpy"| DEV["Galaxy Tab S8+ (Android)"]
    SOLV <-->|"JSONL stdin/stdout"| EGTB[".local_egtb (Py3.12 2048 C++ Core)"]
```

### Package Adjacency Matrix (Verified via AST)

| Package | Files | LOC | Direct Internal Imports | Layer Role |
|---|---:|---:|---|---|
| `(root)` | 3 | 1,338 | `api`, `automation`, `models`, `sim`, `solver`, `synergy_engine`, `vision` | Package version (`0.9.45`), `__main__`, Typer `bbb` CLI |
| `api` | 3 | 1,905 | `automation`, `models`, `sim`, `solver` | Stdlib JSON REST API (`server.py`) & live video/SSE PWA (`live_feed.py`) |
| `automation` | 24 | 26,422 | `models`, `sim`, `solver`, `state`, `synergy_engine`, `vision` | Live runners, shop-turn state machine, gestures, minigames, daily revenue, telemetry |
| `models` | 9 | 6,539 | `solver`, `synergy_engine` | Pydantic v2 domain schemas, Season 8 ability parser, catalog build/compile, unlock registry |
| `sim` | 6 | 7,014 | `models`, `solver`, `state`, `vision` | Tick-based combat engine, ghost boards, virtual match runner, strategy optimizer, live calibration |
| `solver` | 19 | 14,417 | `automation`, `models`, `sim`, `synergy_engine`, `vision` | OR-Tools CP-SAT placement/repacking, board EV, hero policy/strategy, macro LLM, 2048 & Blitz AIs |
| `state` | 2 | 1,223 | `models` | Persistent multi-turn `PersistentBoardTracker` with vision reconciliation |
| `synergy_engine` | 5 | 4,101 | `models`, `solver` | Season 8 multi-relational synergy graph, 19-hero archetypes, Relic/Unique constraint matrix |
| `vision` | 11 | 5,971 | `automation`, `models` | Calibration, OpenCV recognizer, YOLO-OBB, DINOv2 ONNX matcher, RapidOCR, tooltip & battle-log parsers |
| `tools` | 1 | 1 | `(none)` | Namespace stub |

**Coupling Notes (Avoid Circular Import Traps):**
- `models/collection_registry.py` imports `synergy_engine` lazily/at recalc time to rebuild Season 8 synergy matrices after unlocks.
- `solver` imports lightweight helpers from `automation` (`user_feedback`, `board_geometry`) and `vision` (`tooltip`). Keep `models/schemas.py` and `state/board_tracker.py` leaf-clean.
- `BackpackShopTurnAction` uses horizontal mixin composition (`BagOpsMixin`, `StorageOpsMixin`, `ShopOpsMixin`, `UpgradeSwapMixin`, `CustomAction`) plus three extracted value-returning phase helpers in `automation/turn_phases.py` (`BoardObserver`, `ShopPlanner`, `GestureExecutor`).

---

## 2. Entry Points, Interfaces & External Runtimes

### 2.1 CLI Entry Point (`bbb` -> `backpack_brawl_bot.cli:app`)

| Domain | Command | Key Flags / Purpose | Backing Symbols |
|---|---|---|---|
| **Core / Meta** | `bbb version` | Print SemVer (`0.9.45`) | `__version__` |
| | `bbb doctor` | Check Python, deps, ADB devices, AVDs | `cli::doctor` |
| | `bbb calibrate` | Render calibration ROIs onto frame/canvas | `vision/calibration::render_debug_overlay` |
| | `bbb capture-templates` | Slice board cells & shop slots into templates | `vision/templates::slice_board_and_shop` |
| | `bbb solve-demo` | Synthetic CP-SAT + collision-free move demo | `solver/placement`, `solver/plan_diff` |
| **Live Ranked** | `bbb run` | `--live` / `--dry-run`, `--device`, `--hero`, `--max-matches`, `--max-turns`, `--target-win-streak`, `--frames-dir`, `--previews-dir` | `automation/runner::BotRunner` |
| **Revenue & Minigames** | `bbb collect-rewards` | Sweep Home pages for free/earned rewards (0 spend) | `automation/rewards::collect_home_rewards` |
| | `bbb earn` | Full daily revenue engine + ladder hero priority (`--allow-daily-deals`, `--allow-garden`, `--mine-relics`, `--play-events`, `--show-plan`) | `automation/daily_revenue::collect_daily_revenue`, `solver/ladder_scheduler` |
| | `bbb merge-madness` | SOTA 2048 AI (`--leaderboard`, `--theme`, `--time-ratio`, `--target-score`, `--min-best-score`) | `automation/merge_madness_runner`, `solver/merge_madness_solver` |
| | `bbb backpack-blitz` | 8x8 match-3 H.264 stream AI (`--target-score`, `--disjoint-batch`, `--swipe-ms`) | `automation/backpack_blitz_runner`, `solver/backpack_blitz_solver` |
| **Sim & Tuning** | `bbb sim` | Deterministic virtual match sims (`--hero`, `--rank`, `--matches`, `--seed`, `--no-cpsat`, `--compare-no-cpsat`) | `sim/engine::VirtualMatchEngine` |
| | `bbb optimize` | Paired-seed hill-climb over `StrategyConfig` | `sim/optimizer::optimize_strategy` |
| | `bbb sweep-heroes` | Simulate all 10 unlocked heroes at real account levels | `sim/optimizer::sweep_all_heroes` |
| | `bbb replay` | Replay saved board-tracker snapshot vs rank ghosts | `sim/optimizer::replay_tracker_snapshot` |
| | `bbb calibrate-sim` | Mine live JSONL runs into round-normalized calibration feedback | `sim/telemetry::run_closed_loop_calibration` |
| **Catalog & Synergy** | `bbb build-catalog` | Compile all JSON/wiki/encyclopedia sources into `data/catalog_compiled.json` | `models/catalog_compiler::compile_catalog_artifact` |
| | `bbb register-unlock` | Register newly unlocked items/Relics & recalc Season 8 synergies | `models/collection_registry::AccountCollectionRegistry` |
| | `bbb assess-item` | Season 8 item Strengths/Synergies/Weaknesses/Counters report | `synergy_engine/assessor::assess_item` |
| | `bbb assess-board` | Season 8 board legality, 10-axis radar, active/missed synergies, Top-5 upgrades | `synergy_engine/assessor::assess_board` |
| | `bbb synergy-matrix` | Export ranked legal `(Relic, Round-8 Unique)` pairings per hero | `synergy_engine/relic_unique::build_hero_relic_unique_matrix` |
| **Audit & Serving** | `bbb reassess` | Summarize errors, economy & combat bottlenecks from run JSONL | `automation/reassessment::build_reassessment_report` |
| | `bbb audit` | Code-architecture, catalog accuracy, tooltip cache & policy audit | `automation/architecture_audit::run_architecture_and_data_audit` |
| | `bbb serve` | Start local stdlib JSON REST API (`127.0.0.1:8765` default) | `api/server::create_server` |
| | `bbb watch` | Stream live thought feed in terminal or Web PWA (`--web`, port `8766`) | `automation/thought_feed`, `api/live_feed::create_live_feed_server` |

### 2.2 HTTP APIs & Remote PWA Architecture

| Service | File | Default Bind | Routes | Notes |
|---|---|---|---|---|
| **Offline Solver/Sim REST API** | `src/backpack_brawl_bot/api/server.py` | Localhost (`bbb serve`) | `GET /`, `/health`, `/catalog`, `/heroes`; `POST /solve`, `/simulate`, `/compare`, `/replay` | Zero-dep `ThreadingHTTPServer` + Pydantic request validation |
| **Live Video & Thought PWA** | `src/backpack_brawl_bot/api/live_feed.py` | `0.0.0.0:8766` (`scripts/run_live_feed.py`) | `GET /`, `/live`, `/events` (SSE), `/api/screen.jpg`, `/api/stream.mjpeg`, `/api/stream/status`, `/api/thoughts`, `/manifest.webmanifest`, `/sw.js`, `/icon-192.png`, `/icon-512.png` | Reads mirrored live frames from `MaaAdbController` (zero ADB contention while bot runs) or falls back to ADB capture |
| **Cloudflare Edge Proxy** | `cloudflare/src/index.js` (`wrangler.toml`: `bbb-gameboy`) | `https://bbb-gameboy.nicolasdonatelli.workers.dev/live` | Proxies all live PWA routes; `POST /_tunnel/register` (Bearer `REGISTER_SECRET`, strict `*.trycloudflare.com` regex) | HMAC-SHA256 30-day HttpOnly cookie (`bbb_gb_auth`) gated by `ACCESS_PIN` keypad or `?pin=`; KV binding `BBB_TUNNEL_KV`; driven by `scripts/run_cloudflare_tunnel.py` |

### 2.3 External Runtimes & Subprocesses `[EXTERNAL_PROC]`

| Runtime | Wrapper Module | Protocol / Mechanism | Purpose |
|---|---|---|---|
| **MaaFramework (`maafw>=5.16`)** | `automation/controller.py::MaaAdbController` | Native ADB controller + `Resource`/`Tasker` custom callbacks (`assets/maa_resource/pipeline/ranked_loop.json`) | Primary screencap, taps, multi-touch `drag_and_rotate` |
| **MaaTouch (`maatouch`)** | `automation/controller.py::BatchedMaaTouchDriver` | Persistent `adb shell` stdin command stream (`d/m/u/c/w`) | Atomic single-session USB-C drags & 56ms flicks with zero inter-process latency |
| **scrcpy-server + PyAV** | `automation/scrcpy_stream.py::ScrcpyFrameStream` | Pushes `scrcpy-server.jar` to `/data/local/tmp/`, TCP tunnel, H.264 decode via `av` | 30fps low-latency frame stream + animation-settle detection for Merge Madness (replaces 600–1280ms `adb screencap`) |
| **ADB H.264 `screenrecord`** | `automation/backpack_blitz_runner.py::H264StreamGrabber` | `adb exec-out screenrecord --output-format=h264` + PyAV | High-speed match-3 frame grabber for Backpack Blitz |
| **2048EndgameTablebase (GPL-3.0)** | `solver/egtb_2048_worker.py` <- `solver/merge_madness_solver.py::Sota2048Engine` | Persistent `.local_egtb/.venv312/Scripts/python.exe` subprocess over JSONL stdin/stdout | C++ `mover_core.cp312-win_amd64.pyd` + `BatchAIRuntime` + embedded `L3_256`/`L3_512` endgame tablebases (adaptive 2.1x/3.0x search ratio) |
| **ONNXRuntime (`onnxruntime>=1.20`)** | `vision/dinov2_item_matcher.py`, `vision/obb_detector.py`, `vision/ocr.py` (RapidOCR) | DirectML/CUDA/CPU execution providers (note KI-15: 4 CPU threads beat CUDA/8-thread for RapidOCR) | YOLO11-OBB board/storage detection, DINOv2-small visual embeddings, RapidOCR text extraction |
| **Gemini 4 API / OAuth** | `solver/macro_director.py::MacroDirector` | HTTPS JSON REST (`urllib.request`) | Optional bounded macro-strategist for Relic/Unique/Boon picks & midgame audits (`gemini-4-neon` / `gemini-4-neon-low`, 20s–35s timeout) |

---

## 3. Core Runtime Pipelines & State Machines

### 3.1 Ranked Match Loop (`automation/runner.py::BotRunner`) `[HOT_PATH]`

```
[Device Prep] resolve_device_serial (--device > BBB_DEVICE > config/device.yaml > emulator-5554)
   -> ensure_device_online() -> prepare_physical_device() [disables Samsung Game Booster KI-13, resets stale wm size, boosts CPU priority]
   -> _resolve_live_calibration() [1752x2800 -> calibration_1752x2800.yaml; 1080x2400 fallback]

[Poll Loop] per iteration:
   1. frame = controller.screencap()  (mirrors JPEG to live_feed cache)
   2. screen = recognizer.classify_screen(frame)  -> ScreenState enum:
      - HOME         : optional daily_revenue/rewards check -> OCR-guided tap Play Ranked
      - HERO_SELECT  : hero portrait/OCR match -> select target hero (or ladder_scheduler pick) -> tap Play
      - SHOP         : BackpackShopTurnAction.execute_shop_turn()  [watchdog: SHOP_TURN_MAX_S + 180 = 780s]
      - BATTLE       : wait/5.0x speed check -> wait for POST_BATTLE or MATCH_END
      - POST_BATTLE  : detect_extra_heart_offer() -> capture_and_assess_battle_log() (Fight Statistics OCR) -> record_battle_assessment() -> Next Round
      - MATCH_END    : capture_settled_end_board() -> record match outcome -> Continue / Claim
      - POPUP        : dismiss safe popups / update "Not now" / ANR "Wait" / HARD-STOP on "Upload to cloud" without "Get from cloud" (KI-01)
      - UNKNOWN      : OCR recovery -> DeviceSupervisor bounded health recovery -> HARD-STOP on cloud_sync_needs_human
   3. Telemetry sink -> runs/run_<timestamp>.jsonl + runs/live_thoughts.jsonl (ThoughtFeed) + runs/reassessment_report.json
```

### 3.2 Shop Turn Execution Pipeline (`automation/actions.py::BackpackShopTurnAction`) `[HOT_PATH]`

**Turn Budgets (Live vs Dry-Run):**
- `SHOP_TURN_MAX_S = 600.0` (dry-run: 48–90s)
- `SHOP_TURN_MAX_STEPS = 40` (stops early on `ShopPlanner` "fight")
- `SHOP_LIVE_MAX_REROLLS = 10` (stops at gold floor: `🪙 4` rounds 1–2, `🪙 6` later; requires `_has_placement_room`)
- CP-SAT live solve budget: `6.0s` (was `1.5s`)
- Mid-turn exit guard: any frame leaving `SHOP` (Defeat!, Victory!, ANR) aborts immediately and skips CP-SAT + Fight!.

**Ordered Turn Sequence:**
1. **Pre-turn Modals (`shop_ops::_handle_preturn_relic_or_boon`)**: Detects Relic / Round-8 Unique / Boon modal via sprite slot detection (`_detect_reward_modal_slots_x` + DINOv2 `identify_reward_modal_slots`), checks `relic_unique::score_relic_given_board` / `score_unique_given_board_and_relic`, optionally consults `MacroDirector.advise_choice`, handles safe Relic reroll (`RelicRerollEV`), registers any newly seen Relic/item via `collection_registry`.
2. **Board & Storage Observation (`turn_phases::BoardObserver` + `PersistentBoardTracker`)**:
   - `BoardRecognizer.detect_unlocked_mask` + `detect_open_floor_cells` (demotes false bag cells after 2 sightings, KI-08) + `live_mask_has_center` (rows 1..4, cols 2..6).
   - Visual board sync on live runs: `ObbDetector.detect_board_objects()` -> `Dinov2ItemMatcher.recognize_board_and_storage()` reconciled against `PersistentBoardTracker`.
   - Hero exclusive-item self-correction (`_observe_hero_exclusive_item` -> `_hot_switch_hero_in_place` if random-hero or misdetected hero).
3. **Pre-Shop Storage Sweep, Purge & Rescue (`storage_ops::StorageOpsMixin`)**: Evaluates storage pills (`evaluate_storage_item_for_hero`, `assess_critical_storage_failsafe`), rescues high-value items onto board (using `live_repacker::plan_minimum_move_repack` if needed to carve a contiguous pocket), purges junk/seasonal clutter.
4. **Shop Buy/Sell/Swap/Reroll Loop (up to `40` steps)**:
   - Read offers: `recognizer.detect_live_shop_offers()` (coin OCR + coin-color check) -> `Dinov2ItemMatcher.identify_shop_offers()` / `ShopMatcher` -> `vision/tooltip` OCR + `data/tooltip_cache.json` (guarded write: requires confirmed modal + known catalog name, KI-04).
   - Score offers: `hero_policy.py` (caps/tiers/keeps/sell-junk) + `hero_strategy.py` (19-hero contextual scoring) + `solver/synergy.py` (arc fit, craft path, stamina curve, unused-benefit penalty) + `board_ev.py` (`BoardEvaluator.delta_ev`) + `user_feedback.py` (`AVOID`/`PREFER` directives) + `MacroDirector` midgame audit (`_maybe_run_midgame_macro_audit`).
   - Plan next step: pure `turn_phases::ShopPlanner.plan_step()` -> `PlannedShopStep` (`buy` | `reroll` | `lock` | `banish` | `fight`).
   - Execute:
     - **Bags first** (`bag_ops::BagOpsMixin`): `_bag_candidate_plans` ranks floor pockets by fewest 1-cell holes left then shared bag edges.
     - **Items**: drag into pocket; if no pocket and live run, try `upgrade_swap::plan_upgrade_swap` (replaces board victim if `delta_ev >= 5`, max 3/turn; victim goes to Storage if craft partner or epic+, else sold) or `_sell_untracked_weak_board_cell`.
     - **Banish / Lock** (`shop_ops`): fail-closed Banishing Stone (`MAX_BANISHES_PER_MATCH = 5`, `BANISH_MAX_SCORE = -18.0`) and Offer Lock (`LOCK_MIN_SCORE = 18.0`, `LOCK_MAX_GOLD_GAP = 5`).
     - **Reroll**: respects `SHOP_LIVE_MAX_REROLLS`, gold floor, and `_has_placement_room`.
5. **End-of-Turn Optimization & Fight**:
   - `PlacementSolver.solve()` (OR-Tools CP-SAT, 6x9 grid, 4 rotations, bag bonuses, star hits, craft adjacency, stamina balance).
   - `plan_diff::build_move_plan()` -> collision-free `MoveOp` sequence -> `GestureExecutor` / `BatchedMaaTouchDriver`.
   - Optional Crafting Hammer (`storage_vision::is_crafting_hammer_ready`) -> Tap `Fight!`.

### 3.3 Vision & Recognition Stack (`vision/`) `[ML_MODEL]`

| Stage | Module::Symbol | Model / Asset | Input -> Output |
|---|---|---|---|
| **Calibration & Geometry** | `vision/calibration::CalibrationConfig`, `runner::_play_area_xy` | `config/calibration_1752x2800.yaml` (fallback `1080x2400`) | Maps 6x9 grid, 5 storage slots, 5 shop slots, price/HUD ROIs, and height-locked 9:20 normalized coords |
| **Screen & Grid Mask** | `vision/recognizer::BoardRecognizer` | `assets/templates/screens/`, BGR heuristics | `classify_screen` -> `ScreenState`; `detect_unlocked_mask`, `detect_open_floor_cells`, `detect_occupied_cells`, `detect_live_shop_offers` |
| **OBB Detection** | `vision/obb_detector::ObbDetector` | `models/bbb_obb.onnx` (YOLO11-OBB, 10.8 MB) | Frame -> oriented bounding boxes (`BoardObbObject`) for board items, bags & storage blobs |
| **Neural Item ID** | `vision/dinov2_item_matcher::Dinov2ItemMatcher` | `models/dinov2_small_fp16.onnx` (45.5 MB) / `int8` (24.4 MB) + `data/dinov2_sprite_index_v2.{npz,json}` (4,068 embeddings) + `data/dinov2_shop_index_v1.{npz,json}` (855) | Stage-1 DINOv2 cosine Top-K -> Stage-2 foreground-masked HSV/NCC verification -> `MatchCandidate` (board, storage, shop, reward modals, hero portraits) |
| **Fast Shop Template** | `vision/shop_matcher::ShopMatcher` | `assets/templates/items_*` (2,500+ PNGs) | Multi-scale OpenCV shop-slot fallback matcher (`confidence >= 0.70`) |
| **OCR Engine** | `vision/ocr::RapidOcrEngine`, `DigitTemplateOcr` | RapidOCR ONNX (4 CPU threads, KI-15) | `list[OcrBox]` for HUD gold/round/lives/trophies, modal buttons, shop prices, quests |
| **Tooltip & Cache** | `vision/tooltip::parse_tooltip_texts` | `data/tooltip_cache.json` (13,098 sprite-hash entries) | Tap offer -> OCR modal -> `ItemTooltip` (name, rarity, cost, tags, stats, level); triggers `collection_registry` on new unlocks |
| **Post-Battle Diagnostics** | `vision/battle_log::assess_battle_log` | Fight Statistics player/opponent tabs | `BattleLogAssessment`: per-item damage/block/heal/cleanse/debuffs, OoS stamina starvation, 0-block loss flags |

### 3.4 Decision, Solver & Season 8 Synergy Stack (`solver/` + `synergy_engine/`)

- **Domain Constraints (`models/schemas.py`)**: 6x9 grid (`rows=6, cols=9`), 4 CW rotations (`0, 90, 180, 270`) with normalized `rotate_cells`/`rotate_stars` and `unique_rotations` deduplication.
- **CP-SAT Placement (`solver/placement.py::PlacementSolver`)**: Exact constraint programming over all valid `(origin, rotation)` candidates maximizing `base_power + bag_bonuses + active_star_hits + craft_adjacency - stamina_overdraft`; falls back to `solve_greedy()` under tight budgets.
- **Min-Move Pocket Carver (`solver/live_repacker.py::plan_minimum_move_repack`)**: CP-SAT variant minimizing item relocations to open a contiguous footprint for a trapped Storage item.
- **Marginal EV (`solver/board_ev.py::BoardEvaluator`)**: Computes `delta_ev` and `best_swap_for_offer` using per-hero calibrated `EvWeights` (`data/ev_weights_calibrated.json`, 12 heroes calibrated via `solver/ev_calibration.py`).
- **Hero Rules & Strategy (`solver/hero_policy.py` + `solver/hero_strategy.py`)**: Single source of truth across all 19 playable heroes (caps, buy tiers, keeps, sell-junk, Boon/Relic/offer scoring, Relic reroll EV). Thin hero wrappers exist for `enoch_strategy.py` and `ronan_strategy.py`.
- **Season 8 Synergy Engine (`synergy_engine/`)**:
  - `graph.py::SynergyGraph`: Multi-relational graph with 7 edge types (`STAR_BUFFS`, `MECH_FEEDS`, `MECH_STACKS`, `CRAFTS_INTO`, `ABSORBS`, `BAG_SYNERGY`, `ANTI_SYNERGY`), craft DAG, star-clip risk, and 19-hero archetypes.
  - `relic_unique.py`: Enforces Season 8 hard run constraints (`<= 1 Relic`, `<= 1 Round-8 Unique` per run) conditioned on `data/unlocked_relics.json` (25 unlocked / 12 locked) and Starting Hero Bag(s); builds `data/synergy_matrix_s8_account.json` & `docs/synergy_matrix_s8_account.md`.
  - `assessor.py`: Produces 10-axis board radar, active/missed synergies, counter exposure (`cleanse, resist, blind, control, buff_steal, armor_bypass`), and Top-5 upgrades.
- **Bounded LLM Macro Layer (`solver/macro_director.py::MacroDirector`)**: Calls Gemini 4 Neon (`medium` / `low`) only at high-leverage decision points (Relic/Unique/Boon modals, midgame audits); outputs sanitized `MacroDirective` that can reorder/prioritize picks and never overrides hard safety rules or protected sells.

### 3.5 Virtual Simulation & Closed-Loop Calibration (`sim/` + `scripts/`)

```
Live Runs (runs/run_*.jsonl + battle previews)
   |-> scripts/mine_live_runs.py ----------> data/mined_ghosts.json
   |-> sim/telemetry.py (calibrate-sim) ---> data/live_calibration_feedback.json
   |-> solver/ev_calibration.py -----------> data/ev_weights_calibrated.json
   v
sim/engine.py::VirtualMatchEngine  (uses sim/combat.py tick simulator + sim/ghosts.py opponents)
   |-> sim/optimizer.py (paired-seed hill climb) -> data/optimized_strategies.json (13 hero/rank configs)
   |-> scripts/auto_improve.py (regression-gated post-run pipeline)
   |-> scripts/colab_tuning_sync.py + scripts/BBB_Offline_Tuning.ipynb (Google Drive <-> Colab tuning)
```

### 3.6 Minigames & Zero-Spend Daily Revenue (`automation/`)

| Subsystem | Runner + Solver | Transport / Vision | Target & Safety |
|---|---|---|---|
| **Merge Madness (2048)** | `automation/merge_madness_runner.py` + `solver/merge_madness_solver.py::Sota2048Engine` + `solver/egtb_2048_worker.py` | `ScrcpyFrameStream` (30fps H.264) + 56ms `BatchedMaaTouchDriver.execute_flick` + `.local_egtb` C++ Py3.12 worker (`L3_256`/`L3_512`) | Event rewards or Leaderboard Rank #1; theme-aware templates (`ratapocalypse`, etc.); top-bar gem guard |
| **Backpack Blitz (Match-3)** | `automation/backpack_blitz_runner.py` + `solver/backpack_blitz_solver.py::BlitzBoardReader` | `H264StreamGrabber` + disjoint-batch Maatouch swipes | 8x8 gem/power-up lookahead until Event Chest / target score; ticket & gem guard |
| **Daily Revenue Engine** | `automation/daily_revenue.py` + `automation/rewards.py` + `automation/revenue_ledger.py` + `solver/ladder_scheduler.py` | OCR + bright-green button & non-gem-price pixel verification | Sweeps Chests, Quests, Endless Riches (free only), Yule/Advent, Store Daily (coins only), Wild Garden, Relic Mining, Events; tracks cooldowns & UTC midnight reset in ledger; aborts on unexpected paid offer screens |

### 3.7 Catalog Compilation & Auto-Unlock Pipeline (`models/`) `[PERSISTED]`

```
Raw Knowledge Sources:
  data/official_encyclopedia.json (19 heroes, 1,144 items)
  data/wikigg_items.json (942 items) + data/wikigg_recipes.json (470) + data/wikigg_heroes.json (17)
  data/wiki_{guides,buffs_debuffs,item_types,absorb_effects,catalog_enrichment,season_2_items,changelog_90d}.json
  data/unlocked_catalog.json (624) + data/unlocked_heroes.json (10) + data/unlocked_relics.json (25/12)
  data/items_starter.json (22) + data/recipes_starter.json (6) + data/ingame_catalog_shapes.json
        |
        v
  models/catalog_builder.py + models/ability_parser.py (Season 8 star-clause/bag/mechanic parser)
        |
        v
  models/catalog_compiler.py::compile_catalog_artifact()
        |-> data/catalog_compiled.json (1,084 items, 433 2-item recipes, 61 multi-recipes; mtime-validated cache)
        ^
  models/collection_registry.py::AccountCollectionRegistry (live unlock hooks guarded by settle_delay_s > 0)
        |-> atomic JSON update to unlocked_catalog.json / unlocked_relics.json
        |-> invalidates compiled catalog + SynergyGraph + relic_unique caches
        |-> recompiles data/catalog_compiled.json + data/synergy_matrix_s8_account.json + docs/synergy_matrix_s8_account.md
```

---

## 4. Complete Annotated Module Index (All 83 `src/` Modules)

### 4.1 Root Package (`src/backpack_brawl_bot/`) — 3 files, 1,338 LOC

| File | LOC | Tags | Key Symbols | Responsibility |
|---|---:|---|---|---|
| `__init__.py` | 3 | | `__version__ = "0.9.45"` | Package version source for Hatchling |
| `__main__.py` | 6 | | `app()` | Enables `python -m backpack_brawl_bot` |
| `cli.py` | 1,329 | `[ENTRY]` | `app` (25 Typer commands) | Unified `bbb` CLI dispatching live, sim, synergy, audit, catalog, and server commands |

### 4.2 `api/` — 3 files, 1,905 LOC

| File | LOC | Tags | Key Symbols | Responsibility |
|---|---:|---|---|---|
| `api/__init__.py` | 39 | | re-exports | Package exports |
| `api/live_feed.py` | 1,472 | `[SERVER]` | `create_live_feed_server`, `_EmulatorScreenCache`, `_EmulatorVideoStream`, `capture_emulator_jpeg` | Zero-dep stdlib Game Boy PWA video/MJPEG/SSE thought-stream server (`:8766`) |
| `api/server.py` | 394 | `[SERVER]` | `create_server`, `SolveRequest`, `SimulateRequest`, `CompareRequest`, `ReplayRequest` | Stdlib + Pydantic JSON REST API for offline solve/sim/compare/replay |

### 4.3 `automation/` — 24 files, 26,422 LOC

| File | LOC | Tags | Key Symbols | Responsibility |
|---|---:|---|---|---|
| `automation/__init__.py` | 43 | | re-exports | Package exports |
| `automation/actions.py` | 4,699 | `[HOT_PATH]` | `BackpackShopTurnAction`, `BackpackStateRecognition`, `BackpackMenuAction`, `SHOP_TURN_MAX_S=600`, `SHOP_TURN_MAX_STEPS=40`, `SHOP_LIVE_MAX_REROLLS=10` | Main shop-turn orchestrator combining 4 mixins, 3 turn phases, DINOv2/OBB sync, CP-SAT, and Fight! |
| `automation/architecture_audit.py` | 302 | `[AUDIT]` | `ArchitectureAuditReport`, `run_architecture_and_data_audit`, `save_architecture_audit` | Deterministic checks on catalog integrity, tooltip cache hygiene, and hero policies |
| `automation/backpack_blitz_runner.py` | 981 | `[EXTERNAL_PROC]` | `H264StreamGrabber`, `BackpackBlitzReport`, `play_single_blitz_run`, `run_backpack_blitz_until_event_chest` | High-speed match-3 event runner using H.264 stream + Maatouch swipes |
| `automation/bag_ops.py` | 1,344 | `[MIXIN]` | `BagOpsMixin` | Bag placement (`_bag_candidate_plans` hole-closing), board-config optimization, item-drop gestures |
| `automation/board_geometry.py` | 942 | `[PURE]` | `_find_empty_unlocked_cells`, `_has_placement_room`, coordinate/footprint helpers | 6x9 grid pixel geometry, pocket-preserving placement math, bag-target selection |
| `automation/controller.py` | 1,085 | `[EXTERNAL_PROC]` `[HOT_PATH]` | `DeviceController`, `MaaAdbController`, `BatchedMaaTouchDriver`, `DryRunController`, `build_batched_drag_script` | ADB/MaaFramework/MaaTouch input & screencap abstraction; mirrors frames to live feed |
| `automation/daily_revenue.py` | 1,450 | `[SAFETY_CRITICAL]` | `DailyRevenueConfig`, `DailyRevenueReport`, `collect_daily_revenue`, `_sweep_*` (8 surfaces) | Zero-spend daily revenue collector (chests, quests, endless riches, yule, store deals, wild garden, relic mining, events) |
| `automation/device_supervisor.py` | 528 | `[RECOVERY]` | `DeviceSupervisor`, `DeviceHealthAdapter`, `GuestHealthStatus`, `RecoveryResult` | Bounded health-check & recovery loop for stalled/ANR/disconnected live devices |
| `automation/device_target.py` | 211 | `[SAFETY_CRITICAL]` | `resolve_device_serial`, `ensure_device_online`, `prepare_physical_device`, `boost_process_priority` | Device serial resolution, Wi-Fi ADB reconnect, Samsung Game Booster disable (KI-13), native resolution enforcement |
| `automation/merge_madness_runner.py` | 1,165 | `[EXTERNAL_PROC]` | `MergeMadnessReport`, `play_single_merge_madness_run`, `run_merge_madness_until_all_rewards` | SOTA 2048 event/leaderboard runner with scrcpy 30fps stream, 56ms flick, theme auto-detect, reward claim |
| `automation/notifications.py` | 160 | | `resolve_notify_sms`, `push_event_result` | Push/SMS notifications for minigame and event milestones |
| `automation/reassessment.py` | 330 | `[AUDIT]` | `ReassessmentReport`, `build_reassessment_report`, `save_reassessment_report` | Post-run JSONL telemetry analyzer reporting error clusters, economy & combat bottlenecks |
| `automation/revenue_ledger.py` | 416 | `[PERSISTED]` | `HudCurrencies`, `ActiveQuest`, `SurfaceSchedule`, `DailyRevenueState`, `parse_hud_currencies` | Persistent revenue schedule ledger, HUD currency OCR parser, cooldown & UTC midnight reset timers |
| `automation/rewards.py` | 737 | `[SAFETY_CRITICAL]` | `HomeRewardPage`, `RewardSweepResult`, `detect_home_reward_badges`, `collect_home_rewards` | Home-screen red-badge detector and zero-spend free/earned reward claimer |
| `automation/runner.py` | 3,999 | `[HOT_PATH]` `[SAFETY_CRITICAL]` | `BotRunner`, `RunReport`, `run_live`, `run_dry` | Top-level ranked match loop, screen routing, KI-01 cloud-sync hard-stop, battle log capture, JSONL logging |
| `automation/scrcpy_stream.py` | 368 | `[EXTERNAL_PROC]` | `ScrcpyFrameStream` | 30fps H.264 stream via `scrcpy-server` + PyAV with frame-seq & animation-settle detection |
| `automation/shop_ops.py` | 2,577 | `[MIXIN]` `[SAFETY_CRITICAL]` | `ShopOpsMixin`, `banish_rarity_rank`, `banish_max_cost_for_rarity` | Pre-turn Relic/Unique/Boon modal handling, weak-item sell-carve, Banishing Stone, offer lock, Crafting Hammer |
| `automation/storage_ops.py` | 2,778 | `[MIXIN]` | `StorageOpsMixin`, `StorageOfferEval`, `evaluate_storage_item_for_hero`, `assess_critical_storage_failsafe` | Storage rescue, CP-SAT live repacking, Storage selling, seasonal purge, overlay dismissal |
| `automation/storage_vision.py` | 407 | | `is_crafting_hammer_ready`, `detect_android_anr_dismiss_point`, `_is_storage_drawer_open`, `_is_dimmed_modal_open` | Visual predicates for Storage drawer, dimmed modals, Crafting Hammer badge, Android ANR dialog |
| `automation/thought_feed.py` | 437 | `[PERSISTED]` | `ThoughtFeed`, `resolve_live_feed_path`, `run_record_to_thought`, `read_tail_thoughts` | Real-time JSONL thought stream emitter and terminal/SSE adapter (`runs/live_thoughts.jsonl`) |
| `automation/turn_phases.py` | 711 | `[PURE]` | `BoardObserver`, `ShopPlanner`, `GestureExecutor`, `ObservedBoard`, `ScoredOffer`, `PlannedShopStep`, `GestureResult` | Clean value-returning seams separating shop observation, deterministic step planning, and gesture retries |
| `automation/upgrade_swap.py` | 548 | `[MIXIN]` | `UpgradeSwapMixin`, `SwapPlan`, `decide_victim_fate`, `plan_upgrade_swap` | Replaces weak board items with superior shop offers (`delta_ev >= 5`, max 3/turn) when board is full |
| `automation/user_feedback.py` | 204 | `[PERSISTED]` | `ItemDirectives`, `DirectiveCache`, `record_feedback`, `item_directive_delta` | Human-in-the-loop teaching channel injecting live `AVOID`/`PREFER` item scoring deltas |

### 4.4 `models/` — 9 files, 6,539 LOC

| File | LOC | Tags | Key Symbols | Responsibility |
|---|---:|---|---|---|
| `models/__init__.py` | 74 | | re-exports | Package exports |
| `models/ability_parser.py` | 2,084 | `[PURE]` | `StarClause`, `AbilityClause`, `BagSpec`, `ParsedItemAbilities`, `normalize_item_type`, `expand_item_types` | Structured Season 8 ability text, taxonomy, star-clause, mechanic, and bag parser |
| `models/catalog.py` | 89 | | `Catalog`, `load_catalog` | Core in-memory item/recipe catalog container with hero filtering (`for_hero`) |
| `models/catalog_builder.py` | 2,166 | | `slugify_name`, `load_heroes`, `load_full_catalog` | Merges starter seeds, official encyclopedia, wikigg datasets, and account unlock dumps |
| `models/catalog_compiler.py` | 607 | `[PERSISTED]` | `compile_catalog_artifact`, `load_compiled_catalog`, `clear_compiled_catalog_cache` | Build-time compiler + mtime-validated loader for `data/catalog_compiled.json` |
| `models/collection_registry.py` | 694 | `[PERSISTED]` | `AccountCollectionRegistry`, `get_collection_registry`, `UnlockRegistrationResult`, `SynergyRecalculationReport` | Live unlock detector/persister (atomic writes) + automatic catalog & Season 8 synergy recompilation |
| `models/guide_rules.py` | 276 | `[PURE]` | `load_wiki_guides`, `load_wiki_buffs_debuffs`, `load_wiki_item_types`, `load_wiki_absorb_effects`, `reroll_cost` | Structured wiki.gg mechanic rule loaders and economy constants |
| `models/schemas.py` | 322 | `[PURE]` | `Coord`, `StarOffset`, `ItemDef`, `HeroDef`, `RecipeDef`, `PlacedItem`, `ShopOffer`, `ScreenState`, `GridState`, `GameState`, `PlacementSolution`, `MoveOp`, `CPStatReport` | Canonical Pydantic v2 domain models & cached CW rotation geometry |
| `models/wikigg_loader.py` | 227 | | `WikiAbility`, `WikiRecipe`, `WikiItem`, `WikiHeroSkin`, `load_wikigg_*` | Typed Pydantic loaders for `data/wikigg_*.json` datasets |

### 4.5 `sim/` — 6 files, 7,014 LOC

| File | LOC | Tags | Key Symbols | Responsibility |
|---|---:|---|---|---|
| `sim/__init__.py` | 61 | | re-exports | Package exports |
| `sim/combat.py` | 4,156 | `[PURE]` | `simulate_combat`, `CombatEvent`, `CombatResult`, `_WikiCombatSpec`, `_CombatantState`, `FATIGUE_START_SECONDS=30.0` | Deterministic tick-based Season 8 combat engine (cooldowns, stamina, buffs/debuffs, crits, armor, thorns, fatigue) |
| `sim/engine.py` | 1,107 | `[PURE]` | `VirtualMatchEngine`, `StrategyConfig`, `RoundTrace`, `MatchResult`, `BatchReport` | Full multi-round deterministic match simulator (shop rolls, economy, CP-SAT, crafting, combat) |
| `sim/ghosts.py` | 709 | | `GhostArchetype`, `RankProfile`, `GhostBoard`, `generate_ghost_board`, `load_calibrated_profiles` | Seeded rank-tiered opponent ghost generator backed by mined live curves |
| `sim/optimizer.py` | 439 | | `sweep_all_heroes`, `optimize_strategy`, `replay_tracker_snapshot`, `OptimizationResult` | Multi-hero benchmarking, paired-seed `StrategyConfig` hill-climb, and live snapshot replay |
| `sim/telemetry.py` | 542 | `[PERSISTED]` | `calibrate_from_live_runs`, `run_closed_loop_calibration` | Mines live `runs/run_*.jsonl` into round-normalized `data/live_calibration_feedback.json` |

### 4.6 `solver/` — 19 files, 14,417 LOC

| File | LOC | Tags | Key Symbols | Responsibility |
|---|---:|---|---|---|
| `solver/__init__.py` | 31 | | re-exports | Package exports |
| `solver/backpack_blitz_solver.py` | 997 | `[PURE]` | `BlitzBoardReader`, `BlitzBoardGeometry`, `BlitzMove`, `rank_blitz_moves` | 8x8 Backpack Blitz board classifier and match-3/power-up lookahead solver |
| `solver/board_ev.py` | 1,041 | `[PURE]` | `BoardEvaluator`, `EvWeights`, `BoardEval`, `MarginalMoveEval`, `load_calibrated_ev_weights`, `delta_ev`, `best_swap_for_offer` | Marginal Board-EV evaluator aligning shop buy/sell/swap decisions with CP-SAT objectives |
| `solver/board_optimizer.py` | 668 | `[PURE]` | `rank_star_optimal_targets`, `plan_bag_reconfiguration`, `assess_board_configuration` | Star-orientation ranking and bag-layout reconfiguration planner |
| `solver/egtb_2048_worker.py` | 182 | `[EXTERNAL_PROC]` | `main`, `_encode_msb_board`, `_adaptive_time_ratio`, `_clear_line_tier_pair` | Persistent Py3.12 JSONL bridge to `.local_egtb` C++ `BatchAIRuntime` + endgame tablebases |
| `solver/enoch_strategy.py` | 88 | | `score_enoch_offer`, `score_enoch_boon` | Enoch-specific delegation wrapper over `hero_strategy` |
| `solver/ev_calibration.py` | 683 | `[PERSISTED]` | `extract_combat_cohorts_from_runs`, `calibrate_ev_weights_from_ghosts`, `save_calibrated_ev_weights` | Per-hero ghost calibration writing `data/ev_weights_calibrated.json` |
| `solver/hero_policy.py` | 1,376 | `[PURE]` | `HeroItemPolicy`, `get_hero_policy`, `validate_hero_policy` | Single source of truth for per-hero buy tiers, item caps, keeps, and sell-junk rules |
| `solver/hero_strategy.py` | 3,639 | `[HOT_PATH]` `[PURE]` | `HeroProfile`, `RelicRerollEV`, `get_hero_profile`, `score_hero_offer`, `score_hero_boon` | Deep unified scoring engine covering all 19 playable heroes, Boons, and Relic reroll EV |
| `solver/ladder_scheduler.py` | 120 | | `HeroLadderRecommendation`, `load_owned_heroes`, `recommend_ladder_hero` | Quest-aware ranked-ladder hero selector maximizing daily revenue + ELO gain |
| `solver/live_repacker.py` | 204 | `[PURE]` | `RepackMove`, `RepackPlan`, `plan_minimum_move_repack` | Minimum-move OR-Tools CP-SAT repacker carving contiguous pockets for Storage items |
| `solver/macro_director.py` | 615 | `[EXTERNAL_PROC]` | `MacroDirector`, `MacroCandidate`, `MacroDirective`, `build_grounded_prompt`, `sanitize_directive` | Bounded Gemini 4 Neon macro-strategist (Relic/Unique/Boon & midgame audits). **Ownership note: leave untouched unless broken.** |
| `solver/merge_madness_solver.py` | 755 | `[HOT_PATH]` | `Sota2048Engine`, `MergeMadnessBoardReader`, `board_to_bits`, `evaluate_board` | 64-bit bitboard Expectimax 2048 AI + EGTB worker orchestration + exact tier-tracking board reader |
| `solver/placement.py` | 1,307 | `[HOT_PATH]` `[PURE]` | `PlacementSolver`, `build_grid_bag_bonuses`, `solve`, `solve_greedy` | OR-Tools CP-SAT 6x9 backpack placement optimizer (rotations, stars, bag bonuses, craft adjacency) |
| `solver/plan_diff.py` | 139 | `[PURE]` | `build_move_plan` | Collision-free move sequencer transforming current `GridState` into target `PlacementSolution` |
| `solver/ronan_strategy.py` | 88 | | `score_ronan_offer`, `score_ronan_boon` | Ronan-specific delegation wrapper over `hero_strategy` |
| `solver/shop_policy.py` | 236 | `[PURE]` | `ShopPolicy`, `ShopAction`, `choose_shop_actions` | High-level buy/sell/reroll/lock/fight decision policy |
| `solver/stats.py` | 242 | `[PURE]` | `compute_board_stats` | Computes `CPStatReport` (cell util, stamina demand/regen/starvation, DPS, EHP/s, star/bag hits) |
| `solver/synergy.py` | 2,006 | `[PURE]` | `ItemSynergyProfile`, `HeroCapabilityProfile`, `CraftPathEval`, `evaluate_unused_benefit_penalty` | Build-arc detection, dynamic stamina-curve fitting, multi-step craft valuation, unused hero-benefit penalties |

### 4.7 `state/` — 2 files, 1,223 LOC

| File | LOC | Tags | Key Symbols | Responsibility |
|---|---:|---|---|---|
| `state/__init__.py` | 13 | | re-exports | Package exports |
| `state/board_tracker.py` | 1,210 | `[HOT_PATH]` `[PERSISTED]` | `PersistentBoardTracker`, `TrackedItem`, `RoundSnapshot`, `live_mask_has_center` | Multi-turn board memory across rounds with visual reconciliation, stamina tracking, and JSON snapshot persistence |

### 4.8 `synergy_engine/` — 5 files, 4,101 LOC

| File | LOC | Tags | Key Symbols | Responsibility |
|---|---:|---|---|---|
| `synergy_engine/__init__.py` | 87 | | re-exports | Package exports |
| `synergy_engine/assessor.py` | 1,539 | `[PURE]` | `assess_item`, `assess_board`, `to_json_str`, `format_item_assessment_md` | Season 8 item & board Strengths/Synergies/Weaknesses assessor, 10-axis radar, Top-5 upgrades, JSON/MD formatters |
| `synergy_engine/graph.py` | 1,472 | `[PURE]` | `SynergyGraph`, `get_synergy_graph`, `get_hero_archetypes`, `detect_hero_archetypes`, `compute_star_clip_risk` | Multi-relational 7-edge synergy graph, craft DAG, hero compatibility & 19-hero archetype engine |
| `synergy_engine/models.py` | 200 | `[PURE]` | `SynergyEdge`, `HeroArchetype`, `CraftLineage`, `CounterExposure`, `RelicUniquePairAssessment` | Pydantic v2 domain models for Season 8 synergy analysis |
| `synergy_engine/relic_unique.py` | 803 | `[HOT_PATH]` `[PURE]` | `load_account_unlocked_relics`, `validate_run_constraints`, `build_hero_relic_unique_matrix`, `score_relic_given_board`, `score_unique_given_board_and_relic` | Hard-constrained `<=1 Relic` & `<=1 Round-8 Unique` pairing matrix and live modal scorers |

### 4.9 `vision/` — 11 files, 5,971 LOC

| File | LOC | Tags | Key Symbols | Responsibility |
|---|---:|---|---|---|
| `vision/__init__.py` | 59 | | re-exports | Package exports |
| `vision/battle_log.py` | 1,289 | `[HOT_PATH]` | `ItemCombatStat`, `CombatSideStats`, `BattleLogAssessment`, `detect_extra_heart_offer`, `assess_battle_log`, `capture_settled_end_board` | Fight Statistics OCR parser, loss bottleneck diagnostics (stamina starvation, 0-block, low DPS), end-board capture |
| `vision/board_matcher.py` | 417 | | `BoardItemRecognizer`, `BoardMatchHit` | Legacy rotation-aware template board matcher (gated off on live runs in favor of DINOv2 + OBB) |
| `vision/calibration.py` | 176 | | `CalibrationConfig`, `BoardGridConfig`, `RectROI`, `load_calibration`, `render_debug_overlay` | YAML ROI calibration loader, resolution scaling, and debug overlay visualizer |
| `vision/dinov2_item_matcher.py` | 1,550 | `[ML_MODEL]` `[HOT_PATH]` | `Dinov2ItemMatcher`, `MatchCandidate`, `identify_shop_offers`, `identify_reward_modal_slots`, `recognize_board_and_storage`, `match_hero_portrait` | ONNX DINOv2-small visual embedding search + Stage-2 foreground-masked HSV/NCC verification |
| `vision/obb_detector.py` | 442 | `[ML_MODEL]` `[HOT_PATH]` | `ObbDetector`, `ObbDetection`, `BoardObbObject`, `detect_board_objects`, `detect_storage_blobs` | ONNXRuntime YOLO11-OBB detector for board items, bags, and storage pills |
| `vision/ocr.py` | 236 | `[ML_MODEL]` `[HOT_PATH]` | `OcrBox`, `RapidOcrEngine`, `DigitTemplateOcr`, `MaaOcrCallable`, `build_default_ocr` | Pluggable OCR engines + HUD crop preprocessing |
| `vision/recognizer.py` | 864 | `[HOT_PATH]` | `BoardRecognizer` | OpenCV screen classifier, stone/bag mask detector (`_is_locked_stone_bgr`), open-floor detector, HUD & shop-offer readers |
| `vision/shop_matcher.py` | 192 | | `ShopMatcher`, `ShopMatchResult` | Multi-scale OpenCV shop-slot sprite matcher |
| `vision/templates.py` | 85 | | `TemplateLibrary`, `load_templates`, `slice_board_and_shop` | Template asset loader and grid/shop ROI cropper |
| `vision/tooltip.py` | 661 | `[HOT_PATH]` `[PERSISTED]` | `ItemTooltip`, `sprite_hash`, `sanitize_tooltip`, `parse_tooltip_texts`, `load_tooltip_cache` | Shop tooltip OCR parser and sprite-hash disk cache (`data/tooltip_cache.json`) |

### 4.10 `tools/` — 1 file, 1 LOC
- `tools/__init__.py`: Empty namespace placeholder (CLI/scripts live under `scripts/`).

---

## 5. Data, Models, Config & Asset Registry

### 5.1 Configuration (`config/`)
- `config/device.yaml`: Default target serial (`R52T40JLJJL` USB-C Tab S8+; wireless mDNS & emulator fallbacks documented).
- `config/calibration_1752x2800.yaml`: Primary pixel-measured native Tab S8+ calibration (6x9 `board_grid` at `x=231,y=1473,w=1288,h=858`, 5 storage slots, 5 shop & price ROIs, 4 HUD ROIs, 29 named buttons).
- `config/calibration_1080x2400.yaml`: Legacy 9:20 emulator/fallback calibration.

### 5.2 ONNX / ML Models (`models/` + root)
- `models/bbb_obb.onnx` (`10.8 MB`): YOLO11-OBB board/bag/storage object detector (trained via `scripts/train_obb_detector.py`; base checkpoint `yolo11n-obb.pt` in repo root).
- `models/dinov2_small_fp16.onnx` (`45.5 MB`) & `models/dinov2_small_int8.onnx` (`24.4 MB`): DINOv2-small vision encoder for item/shop/modal/portrait matching.

### 5.3 Data Artifacts (`data/` — 30 files)

| Category | File(s) | Scale / Record Count | Producer -> Consumer |
|---|---|---|---|
| **Compiled Catalog** | `catalog_compiled.json` | 1,084 items, 433 recipes, 61 multi-recipes | `catalog_compiler.py` -> runtime `Catalog`, `solver`, `sim`, `synergy_engine` |
| **Account State** | `unlocked_heroes.json` (10), `unlocked_catalog.json` (624), `unlocked_relics.json` (25 unlocked / 12 locked) | Account-specific live snapshot | `scripts/audit_s8_collection.py` & `collection_registry.py` -> `catalog_builder`, `relic_unique`, `ladder_scheduler` |
| **Encyclopedia & Wiki** | `official_encyclopedia.json` (19 heroes, 1,144 items), `wikigg_items.json` (942), `wikigg_recipes.json` (470), `wikigg_heroes.json` (17 heroes, 50 boons, 96 absorbs, 28 heists), `wiki_catalog_enrichment.json` (777), `wiki_changelog_90d.json` (275 changes), `wiki_guides.json`, `wiki_buffs_debuffs.json` (7/8), `wiki_item_types.json` (16), `wiki_absorb_effects.json` (61/38), `wiki_season_2_items.json` (20) | Static/ingested game knowledge | `scripts/ingest_*.py` -> `catalog_builder`, `ability_parser`, `guide_rules`, `sim/combat` |
| **Starter & Shape Seeds** | `items_starter.json` (22), `recipes_starter.json` (6), `ingame_catalog_shapes.json` (3) | Minimal test/fallback seeds | Hand-authored / `scripts/scrape_ingame_catalog.py` -> tests & `catalog_builder` |
| **Vision Indexes & Cache** | `dinov2_sprite_index_v2.{npz,json}` (4,068 vecs, 15.4 MB), `dinov2_shop_index_v1.{npz,json}` (855 vecs, 3.2 MB), `dinov2_sprite_index.{npz,json}` (2,807 legacy), `tooltip_cache.json` (13,098 hashes, 2.6 MB), `hero_portraits/` (11+ heroes) | Visual lookup indices | `dinov2_item_matcher.py`, `tooltip.py` -> live shop/board/hero recognition |
| **Calibration & Strategy** | `ev_weights_calibrated.json` (12 heroes), `optimized_strategies.json` (13 configs), `live_calibration_feedback.json`, `mined_ghosts.json`, `synergy_matrix_s8_account.json` (10 owned / 19 all heroes) | Closed-loop tuning outputs | `ev_calibration`, `sim/optimizer`, `sim/telemetry`, `mine_live_runs`, `relic_unique` -> live `actions.py` & `board_ev.py` |

### 5.4 Static Assets (`assets/` — 2,522 files) & Non-Repo Tooling
- `assets/maa_resource/pipeline/ranked_loop.json`: MaaFramework declarative state-machine pipeline (`RankedEntry` -> 7 screen detectors -> custom actions).
- `assets/templates/`: `items_apk/` (1,008), `items_wikigg/` (810), `items_catalog/` (423), `items_wiki/` (138), `items_live/` (126), `items/` (7), `screens/` (6), `ui/` (3).
- `.local_egtb/`: Local GPL-3.0 `2048EndgameTablebase` checkout + `.venv312` + compiled `native_core/mover_core.cp312-win_amd64.pyd`.
- `.autoresearch/`: Autoresearch harness config (`default_time_budget_minutes: 5`).
- `runs/`: Live telemetry outputs (`run_<ts>.jsonl`, `live_thoughts.jsonl`, `reassessment_report.json`, battle previews).
- **External Campaign Scratch (outside git, KI-11):** `C:/Users/nicol/.gemini/antigravity/brain/6c25336f-0752-4d5f-872a-6a4d3e592605/scratch/` (`run_all_heroes_campaign.py`, `owned_heroes_campaign_state.json` UTF-8 no-BOM, `intervention_reports/`, `opus_adversarial_reviewer.py`, `.anthropic_config.json` — never print secrets).

---

## 6. Scripts (`scripts/`) & Test Suite (`tests/`) Map

### 6.1 Utility & Pipeline Scripts (19 active source files + 12 pycache)

| Group | Scripts | Purpose |
|---|---|---|
| **Data Ingestion** | `ingest_official_encyclopedia.py`, `ingest_wikigg_items.py`, `ingest_wikigg_heroes.py`, `ingest_wiki_changelog.py`, `audit_wiki_rarity_pages.py`, `fetch_wikigg_sprites.py`, `scrape_ingame_catalog.py`, `audit_s8_collection.py` | Sync official/wiki.gg datasets, sprites, and Tab S8+ account collection (heroes/relics/items) |
| **ML & Tuning** | `train_obb_detector.py`, `mine_live_runs.py`, `auto_improve.py`, `run_offline_sweep.py`, `colab_tuning_sync.py`, `BBB_Offline_Tuning.ipynb`, `periodic_improve.ps1` | Train YOLO11-OBB, mine live logs, run closed-loop sim calibration & Google Colab sweeps |
| **Live Feed & Ops** | `run_live_feed.py`, `start_live_feed.ps1`, `run_cloudflare_tunnel.py`, `start_cloudflare_tunnel.ps1` | Launch local `:8766` PWA server and supervise Cloudflare Quick Tunnel registration |

### 6.2 Test Suite (`tests/` — 68 pytest modules)
- **Lint (mandatory `--no-cache`):** `.\.venv\Scripts\ruff.exe check --no-cache <files>`
- **Targeted Tests:** `.\.venv\Scripts\pytest.exe -q tests/<file>.py`
- **Coverage Clusters:**
  - *Automation & Safety:* `test_automation.py`, `test_actions_accuracy.py`, `test_p0_runner_and_vision.py`, `test_p0_shop_automation.py`, `test_p0_storage_and_buyback.py`, `test_banish_safety.py`, `test_upgrade_swap.py`, `test_storage_offer_scoring.py`, `test_storage_spill_failsafe.py`, `test_seasonal_storage_purge.py`, `test_relic_reroll_modal_and_postloss_speedups.py`, `test_bonus_rounds_and_5x_speed.py`, `test_hardening_and_gameplay.py`
  - *Vision & Recognition:* `test_hero_detection_and_self_correction.py`, `test_season8_calibration.py`, `test_speedups.py`, `test_video_intelligence_upgrades.py`
  - *Solver, EV & Synergy:* `test_solver.py`, `test_p0_solver_and_overflow.py`, `test_cpsat_catalog.py`, `test_board_ev.py`, `test_hero_strategy.py`, `test_strategy.py`, `test_phase2_hero_boosts.py`, `test_synergy_engine.py`, `test_ability_parser.py`, `test_collection_registry.py`, `test_compiled_catalog.py`
  - *Sim & Combat:* `test_combat_season8.py`, `test_sim_combat_mechanics.py`
  - *Revenue, Feedback & Feeds:* `test_daily_revenue.py`, `test_thought_feed.py`, `test_user_feedback.py`, `test_social_ingestion_2026_12_19.py`

---

## 7. Hard Operational Invariants & Known Failure Modes

### 7.1 Non-Negotiable Invariants
1. **Zero-Spend Fail-Closed Rule:** Every spend path (buy, reroll, Boon/Relic pick, banish, daily deals, endless riches) MUST act only on positive evidence (exact OCR token, exact coin-color/gold delta, verified non-gem button). Missing evidence = no-op.
2. **Account Safety (KI-01):** `_handle_unknown_screen` in `runner.py` taps ONLY `"Get from cloud"`. If only `"Upload to cloud"` is visible, bot hard-stops with `stop_reason="cloud_sync_needs_human"`. Never run `pm clear`.
3. **Device Concurrency & Geometry:** One `bbb.exe` per device; never send `adb shell input` while `bbb.exe` runs. Tab S8+ stays at native `1752x2800` / density `340` with Classic inventory skin and permanent `5.0x` battle speed. Unity renders height-locked with horizontal wood margins (`runner::_play_area_xy`).
4. **Budget Coupling:** `SHOP_TURN_MAX_S` (`600s` in `actions.py`) and runner round watchdog (`SHOP_TURN_MAX_S + 180 = 780s` in `runner.py`) must always be updated together.
5. **File Ownership:** Leave `solver/macro_director.py` alone unless broken; re-read exact target lines before editing `shop_ops.py` or `actions.py`.

### 7.2 Active Known Issues (`AGENTS.md` §7)
- `KI-02` (Critical): `emulator-5554` stuck loading (Play Integrity) — halted; use Tab S8+.
- `KI-03` (High): MaaFramework `screencap()` / `click()` `.wait()` calls lack a hard timeout deadline.
- `KI-04` (High): Historical entries in `data/tooltip_cache.json` (13,098 keys) were not retroactively purged after write-gating was added.
- `KI-05` (High): Hero stagnation bottlenecks (`low_dps`, `economy_deficit`, `stamina_starvation`, low shield/0-block losses, storage-rescue leaks).
- `KI-08` (Medium): Stone/bag BGR classifier (`recognizer._is_locked_stone_bgr`) sensitive to dimmed frames & dark bags; open-floor demotion (2 consecutive sightings) mitigates floor drops.
- `KI-10` (Medium): `_screen_gray_half_cache` in `recognizer.py` does not auto-invalidate on template reload.
- `KI-13/14/15` (Medium): Samsung Game Booster touch lock (auto-disabled by `prepare_physical_device`), Wi-Fi ADB sleep drop on battery (prefer USB-C `R52T40JLJJL` plugged in), RapidOCR best at 4 CPU threads (do not switch to CUDA or 8 threads).

---

## 8. LLM Modification Routing Table

| Task / Change Goal | Primary File(s) to Read & Edit | Verification Target(s) |
|---|---|---|
| Add/fix CLI command | `src/backpack_brawl_bot/cli.py` | `tests/test_automation.py` |
| Fix screen routing, popups, or cloud-sync guard | `src/backpack_brawl_bot/automation/runner.py` | `tests/test_p0_runner_and_vision.py`, `tests/test_automation.py` |
| Change shop turn loop, budgets, or phase flow | `src/backpack_brawl_bot/automation/actions.py`, `turn_phases.py` | `tests/test_p0_shop_automation.py`, `tests/test_actions_accuracy.py` |
| Fix Relic/Unique/Boon modals, Banish, Lock, Hammer | `src/backpack_brawl_bot/automation/shop_ops.py`, `synergy_engine/relic_unique.py` | `tests/test_banish_safety.py`, `tests/test_relic_reroll_modal_and_postloss_speedups.py` |
| Fix Storage rescue, purge, or overflow failsafe | `src/backpack_brawl_bot/automation/storage_ops.py`, `storage_vision.py`, `solver/live_repacker.py` | `tests/test_p0_storage_and_buyback.py`, `tests/test_storage_spill_failsafe.py`, `tests/test_seasonal_storage_purge.py` |
| Tune bag placement or upgrade swaps | `src/backpack_brawl_bot/automation/bag_ops.py`, `board_geometry.py`, `upgrade_swap.py` | `tests/test_upgrade_swap.py`, `tests/test_p0_solver_and_overflow.py` |
| Tune per-hero buy caps, tiers, or scoring | `src/backpack_brawl_bot/solver/hero_policy.py`, `hero_strategy.py`, `synergy.py` | `tests/test_hero_strategy.py`, `tests/test_strategy.py`, `tests/test_phase2_hero_boosts.py` |
| Change CP-SAT objective or move sequencing | `src/backpack_brawl_bot/solver/placement.py`, `plan_diff.py`, `board_ev.py` | `tests/test_solver.py`, `tests/test_board_ev.py`, `tests/test_cpsat_catalog.py` |
| Update Season 8 synergy graph or item/board assessor | `src/backpack_brawl_bot/synergy_engine/{graph,relic_unique,assessor,models}.py` | `tests/test_synergy_engine.py` |
| Fix board/shop/modal/portrait visual recognition | `src/backpack_brawl_bot/vision/{recognizer,obb_detector,dinov2_item_matcher,tooltip}.py` | `tests/test_hero_detection_and_self_correction.py`, `tests/test_season8_calibration.py` |
| Fix Fight Statistics OCR or loss diagnostics | `src/backpack_brawl_bot/vision/battle_log.py`, `automation/reassessment.py` | `tests/test_p0_runner_and_vision.py` |
| Fix ADB/MaaTouch drags, flicks, or scrcpy streaming | `src/backpack_brawl_bot/automation/{controller,scrcpy_stream,device_target}.py` | `tests/test_speedups.py` |
| Update catalog compilation, ability parsing, or auto-unlocks | `src/backpack_brawl_bot/models/{ability_parser,catalog_builder,catalog_compiler,collection_registry}.py` | `tests/test_ability_parser.py`, `tests/test_compiled_catalog.py`, `tests/test_collection_registry.py` |
| Fix combat simulation mechanics or ghost calibration | `src/backpack_brawl_bot/sim/{combat,engine,ghosts,telemetry}.py`, `solver/ev_calibration.py` | `tests/test_combat_season8.py`, `tests/test_sim_combat_mechanics.py` |
| Update Merge Madness (2048) or Backpack Blitz AI | `automation/{merge_madness_runner,backpack_blitz_runner}.py`, `solver/{merge_madness_solver,egtb_2048_worker,backpack_blitz_solver}.py` | Targeted runner/solver tests |
| Update zero-spend daily revenue or home rewards | `src/backpack_brawl_bot/automation/{daily_revenue,rewards,revenue_ledger}.py` | `tests/test_daily_revenue.py` |
| Modify live viewer PWA or Cloudflare Worker proxy | `src/backpack_brawl_bot/api/live_feed.py`, `cloudflare/src/index.js`, `scripts/run_cloudflare_tunnel.py` | `tests/test_thought_feed.py` |
