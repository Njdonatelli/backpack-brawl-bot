# Changelog

All notable changes to `backpack-brawl-bot` follow [Semantic Versioning](https://semver.org/).

## Versioning Policy

- **`0.9.x`** — Active Ronan ranked 15-trophy tuning, vision/repacking refinements, and live-run fixes (replaces legacy ad-hoc `vNN` run numbers).
- **`1.0.0`** — First verified 15-trophy Ranked Victory milestone (Ronan) + clean multi-hero baseline.
- **`1.x.0`** — New hero support and hero-specific strategies (`Enoch`, `Chana`, `Nymphedora`, etc.) or major vision/solver capabilities.
- **`1.x.y`** — Patch fixes, calibration updates, and reassessment tuning per hero.

Single source of truth: `src/backpack_brawl_bot/__init__.py` (`__version__`), consumed dynamically by `pyproject.toml` (`hatchling`), `bbb version` / `bbb --version` / `bbb doctor`, live JSONL `live_start` logs, and `reassessment_report.json`.

---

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
