"""Typer CLI (`bbb`) for Backpack Brawl Bot."""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import typer

from backpack_brawl_bot.api import create_server
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.runner import BotRunner
from backpack_brawl_bot.models import Coord, GridState, PlacedItem, load_catalog
from backpack_brawl_bot.sim import StrategyConfig, VirtualMatchEngine
from backpack_brawl_bot.solver import PlacementSolver, build_move_plan
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    build_default_ocr,
    load_calibration,
    load_templates,
    render_debug_overlay,
    slice_board_and_shop,
)

app = typer.Typer(name="bbb", help="Backpack Brawl Bot CLI.", no_args_is_help=True)

DEFAULT_CALIBRATION = Path("config/calibration_1080x2400.yaml")
DEFAULT_TEMPLATES = Path("assets/templates")


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _run_cmd_with_timeout(args: list[str], timeout: int = 3) -> str:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = proc.stdout.strip() or proc.stderr.strip()
        return out if out else "(empty output)"
    except subprocess.TimeoutExpired:
        return f"UNRESPONSIVE (timed out after {timeout}s)"
    except FileNotFoundError:
        return f"not found ({args[0]})"


def _find_emulator_exe() -> str:
    """Resolve emulator.exe from PATH or standard Android SDK location."""
    found = shutil.which("emulator")
    if found:
        return found
    sdk_emu = (
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Android"
        / "Sdk"
        / "emulator"
        / "emulator.exe"
    )
    return str(sdk_emu) if sdk_emu.exists() else "emulator"


@app.command()
def doctor() -> None:
    """Check Python, dependencies, ADB devices, and available AVDs."""
    typer.echo(f"Python:  {sys.version.split()[0]}")
    typer.echo(f"maafw:   {_pkg_version('maafw')}")
    typer.echo(f"ortools: {_pkg_version('ortools')}")
    typer.echo(f"cv2:     {cv2.__version__}")
    adb_out = _run_cmd_with_timeout(["adb", "devices"], timeout=3)
    typer.echo("ADB devices:")
    typer.echo(f"  {adb_out}")
    for line in adb_out.splitlines():
        m = re.match(r"^(emulator-\d+)\s+device\b", line.strip())
        if m:
            serial = m.group(1)
            boot = _run_cmd_with_timeout(
                ["adb", "-s", serial, "shell", "getprop", "sys.boot_completed"], timeout=3
            )
            size = _run_cmd_with_timeout(["adb", "-s", serial, "shell", "wm", "size"], timeout=3)
            pkg = _run_cmd_with_timeout(
                ["adb", "-s", serial, "shell", "pm", "path", "com.rapidfiregames.backpackbrawl"],
                timeout=3,
            )
            typer.echo(f"  [{serial}] boot={boot} | size={size} | backpack_brawl={pkg}")
    typer.echo("AVD list:")
    typer.echo(f"  {_run_cmd_with_timeout([_find_emulator_exe(), '-list-avds'], timeout=3)}")


@app.command()
def calibrate(
    screenshot: Annotated[Path | None, typer.Option("--screenshot", help="Optional input screenshot.")] = None,
    out: Annotated[Path, typer.Option("--out", help="Output overlay PNG path.")] = Path("debug_calibration.png"),
    config: Annotated[Path, typer.Option("--config", help="Calibration YAML path.")] = DEFAULT_CALIBRATION,
) -> None:
    """Render calibration ROIs onto a screenshot (or blank canvas) for verification."""
    cfg = load_calibration(config)
    if screenshot is not None:
        image = cv2.imread(str(screenshot))
        if image is None:
            raise typer.BadParameter(f"Could not read screenshot: {screenshot}")
    else:
        image = np.zeros((cfg.resolution.height, cfg.resolution.width, 3), dtype=np.uint8)

    overlay = render_debug_overlay(image, cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), overlay)
    typer.echo(f"Wrote calibration overlay to {out}")


@app.command("capture-templates")
def capture_templates(
    screenshot: Annotated[Path, typer.Option("--screenshot", help="Input screenshot to slice.")],
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Output directory.")] = Path("assets/templates/raw"),
    config: Annotated[Path, typer.Option("--config", help="Calibration YAML path.")] = DEFAULT_CALIBRATION,
) -> None:
    """Slice board cells and shop slots from a screenshot into template candidates."""
    cfg = load_calibration(config)
    image = cv2.imread(str(screenshot))
    if image is None:
        raise typer.BadParameter(f"Could not read screenshot: {screenshot}")
    written = slice_board_and_shop(image, cfg, out_dir)
    typer.echo(f"Saved {len(written)} template crops to {out_dir}")


@app.command("solve-demo")
def solve_demo(
    time_limit: float = typer.Option(1.5, "--time-limit", help="CP-SAT solver time limit (s)."),
) -> None:
    """Run a synthetic CP-SAT placement + move-plan demo on starter items."""
    catalog = load_catalog()
    rows, cols = 5, 7
    unlocked = [[True for _ in range(cols)] for _ in range(rows)]
    placed = [
        PlacedItem(instance_id="inst_1", item_id="wooden_sword", origin=Coord(row=0, col=0), rotation=0),
        PlacedItem(instance_id="inst_2", item_id="whetstone", origin=Coord(row=0, col=2), rotation=0),
        PlacedItem(instance_id="inst_3", item_id="leather_cap", origin=Coord(row=2, col=0), rotation=0),
        PlacedItem(instance_id="inst_4", item_id="red_apple", origin=Coord(row=2, col=3), rotation=0),
        PlacedItem(instance_id="inst_5", item_id="wooden_buckler", origin=Coord(row=3, col=1), rotation=0),
    ]
    grid = GridState(
        rows=rows,
        cols=cols,
        unlocked_mask=unlocked,
        bag_bonuses={},
        placed_items=placed,
        storage_items=[],
    )
    solver = PlacementSolver(time_limit_s=time_limit)
    solution = solver.solve(grid, catalog)
    moves = build_move_plan(grid, solution, catalog)

    board_chars = [["." for _ in range(cols)] for _ in range(rows)]
    for idx, p in enumerate(solution.placements):
        ch = chr(ord("A") + (idx % 26))
        item_def = catalog.get_item(p.item_id)
        for cell in p.occupied_cells(item_def):
            if 0 <= cell.row < rows and 0 <= cell.col < cols:
                board_chars[cell.row][cell.col] = ch

    typer.echo(
        f"Status: {solution.status} | Objective: {solution.objective_value:.2f} | "
        f"Star hits: {solution.active_star_hits} | Craft pairs: {len(solution.craft_pairs)} | "
        f"Time: {solution.solve_ms:.1f}ms"
    )
    for row in board_chars:
        typer.echo("  " + " ".join(row))
    typer.echo(f"Move plan ({len(moves)} ops):")
    for op in moves:
        typer.echo(f"  - {op.kind} {op.item_id} {op.src_cell} -> {op.dst_cell} (rot={op.rotation_steps})")


@app.command()
def run(
    device: Annotated[str, typer.Option("--device", help="ADB device serial/address.")] = "emulator-5554",
    hero: Annotated[str, typer.Option("--hero", help="Hero to select in Ranked mode.")] = "ronan",
    live: Annotated[bool, typer.Option("--live/--dry-run", help="Run against live ADB or dry-run.")] = False,
    max_matches: Annotated[int, typer.Option("--max-matches", help="Maximum matches to run.")] = 1,
    max_turns: Annotated[int, typer.Option("--max-turns", help="Maximum turns per run.")] = 30,
    target_win_streak: Annotated[int, typer.Option("--target-win-streak", help="Stop after N consecutive Ranked wins (0=disabled).")] = 0,
    frames_dir: Annotated[Path | None, typer.Option("--frames-dir", help="Optional directory of PNG frames for dry-run.")] = None,
    previews_dir: Annotated[Path | None, typer.Option("--previews-dir", help="Optional directory for compressed (<150 KB) JPEG previews.")] = None,
    config: Annotated[Path, typer.Option("--config", help="Calibration YAML path.")] = DEFAULT_CALIBRATION,
) -> None:
    """Run the Backpack Brawl Bot loop (defaults to --dry-run)."""
    catalog = load_catalog()
    calibration = load_calibration(config)
    templates = load_templates(DEFAULT_TEMPLATES)
    ocr_fn = build_default_ocr(DEFAULT_TEMPLATES)
    recognizer = BoardRecognizer(
        cal=calibration,
        templates=templates,
        catalog=catalog,
        ocr_fn=ocr_fn,
    )
    runner = BotRunner(catalog=catalog, calibration=calibration, recognizer=recognizer)

    if live:
        report = runner.run_live(
            device_address=device,
            hero=hero,
            max_matches=max_matches,
            max_turns=max_turns,
            target_win_streak=target_win_streak,
            save_previews_dir=previews_dir,
        )
    else:
        frames: list[np.ndarray] = []
        if frames_dir is not None and frames_dir.exists():
            for p in sorted(frames_dir.glob("*.png")):
                img = cv2.imread(str(p))
                if img is not None:
                    frames.append(img)
        ctrl = DryRunController(frames=frames or None)
        report = runner.run_dry(controller=ctrl, max_matches=max_matches, max_turns=max_turns)

    typer.echo(
        f"Run complete ({report.mode}): turns={report.turns_executed}, "
        f"matches={report.matches_completed}, wins={report.wins}, "
        f"streak={report.consecutive_wins}/{report.max_win_streak}, "
        f"gestures={report.gestures_count}, log={report.log_path}"
    )


@app.command()
def sim(
    hero: Annotated[str, typer.Option("--hero", help="Hero name or id (e.g. enoch, ronan).")] = "enoch",
    rank: Annotated[str, typer.Option("--rank", help="Opponent rank tier (bronze..legendary).")] = "heroic",
    matches: Annotated[int, typer.Option("--matches", help="Number of matches to simulate.")] = 50,
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 42,
    no_cpsat: Annotated[bool, typer.Option("--no-cpsat", help="Use greedy placement instead of CP-SAT.")] = False,
    compare_no_cpsat: Annotated[
        bool,
        typer.Option("--compare-no-cpsat", help="Compare CP-SAT against greedy baseline on identical seeds."),
    ] = False,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Optional path to save JSON report.")] = None,
) -> None:
    """Run deterministic virtual match simulations."""
    engine = VirtualMatchEngine()

    if compare_no_cpsat:
        strat_a = StrategyConfig(name="cpsat", use_cpsat=True)
        strat_b = StrategyConfig(name="greedy_no_cpsat", use_cpsat=False)
        report = engine.compare_strategies(
            hero=hero,
            strategy_a=strat_a,
            strategy_b=strat_b,
            n_matches=matches,
            rank=rank,
            base_seed=seed,
        )
        typer.echo(
            f"Compare ({report.hero} @ {report.rank}, n={report.n_matches}, seed={report.base_seed}) "
            f"in {report.elapsed_s:.2f}s:"
        )
        typer.echo(
            f"  CP-SAT:  win_rate={report.strategy_a.match_win_rate * 100:.1f}% | "
            f"avg_trophies={report.strategy_a.avg_trophies:.2f} | "
            f"round_wr={report.strategy_a.avg_round_win_rate * 100:.1f}% | "
            f"stars={report.strategy_a.avg_star_hits:.2f} | "
            f"crafts={report.strategy_a.avg_crafts:.2f} | "
            f"time={report.strategy_a.elapsed_s:.2f}s"
        )
        typer.echo(
            f"  Greedy:  win_rate={report.strategy_b.match_win_rate * 100:.1f}% | "
            f"avg_trophies={report.strategy_b.avg_trophies:.2f} | "
            f"round_wr={report.strategy_b.avg_round_win_rate * 100:.1f}% | "
            f"stars={report.strategy_b.avg_star_hits:.2f} | "
            f"crafts={report.strategy_b.avg_crafts:.2f} | "
            f"time={report.strategy_b.elapsed_s:.2f}s"
        )
        typer.echo(
            f"  Delta (CP-SAT - Greedy): trophies={report.trophy_delta:+.2f} | "
            f"match_wr={report.match_win_rate_delta * 100:+.1f}pp | "
            f"round_wr={report.round_win_rate_delta * 100:+.1f}pp | "
            f"stars={report.star_hits_delta:+.2f}"
        )
        if json_out is not None:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
            typer.echo(f"Wrote comparison report to {json_out}")
        return

    strategy = StrategyConfig(
        name="greedy_no_cpsat" if no_cpsat else "cpsat",
        use_cpsat=not no_cpsat,
    )
    batch = engine.run_batch(
        hero=hero,
        n_matches=matches,
        rank=rank,
        base_seed=seed,
        strategy=strategy,
    )
    typer.echo(
        f"Sim ({batch.hero} @ {batch.rank}, {batch.strategy_name}, n={batch.n_matches}, "
        f"seed={batch.base_seed}) in {batch.elapsed_s:.2f}s:"
    )
    typer.echo(
        f"  match_win_rate={batch.match_win_rate * 100:.1f}% | "
        f"avg_trophies={batch.avg_trophies:.2f} (median={batch.median_trophies:.1f}) | "
        f"round_wr={batch.avg_round_win_rate * 100:.1f}%"
    )
    typer.echo(
        f"  avg_rounds={batch.avg_rounds_played:.1f} | "
        f"avg_cells={batch.avg_unlocked_cells:.1f} | "
        f"avg_stars={batch.avg_star_hits:.2f} | "
        f"avg_crafts={batch.avg_crafts:.2f} | "
        f"avg_solve_ms={batch.avg_solve_ms_per_match:.1f}ms"
    )
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(batch.model_dump(), indent=2), encoding="utf-8")
        typer.echo(f"Wrote batch report to {json_out}")


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind TCP port.")] = 8765,
) -> None:
    """Start the local stdlib HTTP REST API server."""
    server = create_server(host=host, port=port)
    bound_host, bound_port = server.server_address[:2]
    typer.echo(f"Serving Backpack Brawl Bot API on http://{bound_host}:{bound_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        typer.echo("Shutting down server...")
    finally:
        server.server_close()
