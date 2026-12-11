# Backpack Brawl Bot

> **Agents:** read [`AGENTS.md`](AGENTS.md) before running or editing the bot. Propose changes to it through [`docs/agent_addenda/`](docs/agent_addenda/README.md).

Automated Android bot for **Backpack Brawl** using **MaaFramework**, **OpenCV**, and **OR-Tools CP-SAT**.

## Architecture

- `models/`: Pydantic v2 domain schemas (`Coord`, `ItemDef`, `PlacedItem`, `GridState`, `GameState`, `MoveOp`) and starter item/recipe catalog (`data/items_starter.json`, `data/recipes_starter.json`).
- `vision/`: Calibration ROI loader (`config/calibration_1080x2400.yaml`), template library, debug overlay renderer, and `BoardRecognizer`.
- `solver/`: OR-Tools CP-SAT `PlacementSolver` (rotations, bag bonuses, star synergies, adjacency crafting), `ShopPolicy`, and `build_move_plan`.
- `automation/`: `DeviceController` protocol, `MaaAdbController` (multi-touch `drag_and_rotate`), `DryRunController`, MaaFramework `CustomRecognition`/`CustomAction` handlers, `assets/maa_resource/pipeline/ranked_loop.json`, and `BotRunner`.
- `cli.py`: `bbb` Typer CLI.

## Setup

```powershell
uv venv --python 3.13
uv pip install -e ".[dev]"
```

## CLI Usage

```powershell
# Check Python, dependencies, ADB devices, and AVDs
.\.venv\Scripts\bbb doctor

# Render calibration ROIs onto a screenshot or blank canvas
.\.venv\Scripts\bbb calibrate --out debug_calibration.png

# Slice board cells and shop slots into template candidates
.\.venv\Scripts\bbb capture-templates --screenshot path\to\shop.png

# Run synthetic CP-SAT placement + move-plan demo
.\.venv\Scripts\bbb solve-demo

# Run bot loop (defaults to --dry-run; writes JSONL telemetry to runs/)
.\.venv\Scripts\bbb run --dry-run --max-turns 5
```

## Template Onboarding

1. Capture a `1080x2400` shop screenshot on your emulator.
2. Run `bbb capture-templates --screenshot shop.png --out-dir assets/templates/raw`.
3. Move and rename verified item crops into `assets/templates/<item_id>.png` (matching IDs in `data/items_starter.json`).

## Terms of Service & Ban Risk Warning

> **Warning:** Automating Ranked-Mode gameplay may violate the game's Terms of Service and can result in account suspension or permanent bans. Use `--dry-run` for offline testing and exercise caution with `--live`.
