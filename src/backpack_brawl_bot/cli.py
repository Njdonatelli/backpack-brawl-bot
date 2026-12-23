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

from backpack_brawl_bot import __version__
from backpack_brawl_bot.api import create_server
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.device_target import (
    ensure_device_online,
    is_emulator_serial,
    prepare_physical_device,
    resolve_device_serial,
)
from backpack_brawl_bot.automation.runner import BotRunner
from backpack_brawl_bot.models import Coord, GridState, PlacedItem, load_catalog, load_full_catalog
from backpack_brawl_bot.sim import (
    StrategyConfig,
    VirtualMatchEngine,
    optimize_strategy,
    replay_tracker_snapshot,
    sweep_all_heroes,
)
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


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"backpack-brawl-bot {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            help="Show package version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Backpack Brawl Bot CLI."""


@app.command()
def version() -> None:
    """Print the current backpack-brawl-bot SemVer version."""
    typer.echo(__version__)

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


def _resolve_live_device(device: str | None) -> str:
    """Resolve the target serial, reconnect Wi-Fi ADB, and clear tap-blocking device settings."""
    serial = resolve_device_serial(device)
    if not ensure_device_online(serial):
        raise typer.BadParameter(f"ADB device {serial} is not online (see `adb devices`).")
    prep = prepare_physical_device(serial)
    for note in prep.changed + prep.warnings:
        typer.echo(f"[device {serial}] {note}", err=True)
    return serial


def _resolve_live_calibration(config: Path, serial: str) -> Path:
    """Auto-select a resolution-matched calibration YAML (e.g. native 1752x2800 on Tab S8+)."""
    if config != DEFAULT_CALIBRATION:
        return config
    from backpack_brawl_bot.automation.device_target import get_device_display_size

    disp_size = get_device_display_size(serial)
    if disp_size:
        candidate_cfg = DEFAULT_CALIBRATION.parent / f"calibration_{disp_size}.yaml"
        if candidate_cfg.exists():
            return candidate_cfg
    return config


@app.command()
def doctor() -> None:
    """Check Python, dependencies, ADB devices, and available AVDs."""
    typer.echo(f"bbb:     {__version__}")
    typer.echo(f"Python:  {sys.version.split()[0]}")
    typer.echo(f"maafw:   {_pkg_version('maafw')}")
    typer.echo(f"ortools: {_pkg_version('ortools')}")
    typer.echo(f"cv2:     {cv2.__version__}")
    adb_out = _run_cmd_with_timeout(["adb", "devices"], timeout=3)
    typer.echo("ADB devices:")
    typer.echo(f"  {adb_out}")
    target = resolve_device_serial(None)
    kind = "emulator" if is_emulator_serial(target) else "real device"
    typer.echo(f"Target device ({kind}): {target}")
    for line in adb_out.splitlines():
        m = re.match(r"^(\S+)\s+device\b", line.strip())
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
    device: Annotated[str | None, typer.Option("--device", help="ADB device serial/address. Default: BBB_DEVICE env, then config/device.yaml, then emulator-5554.")] = None,
    hero: Annotated[str, typer.Option("--hero", help="Hero to select in Ranked mode.")] = "ronan",
    live: Annotated[bool, typer.Option("--live/--dry-run", help="Run against live ADB or dry-run.")] = False,
    max_matches: Annotated[int, typer.Option("--max-matches", help="Maximum matches to run.")] = 1,
    max_turns: Annotated[int, typer.Option("--max-turns", help="Maximum turns per run.")] = 30,
    target_win_streak: Annotated[int, typer.Option("--target-win-streak", help="Stop after N consecutive Ranked wins (0=disabled).")] = 0,
    frames_dir: Annotated[Path | None, typer.Option("--frames-dir", help="Optional directory of PNG frames for dry-run.")] = None,
    previews_dir: Annotated[Path | None, typer.Option("--previews-dir", help="Optional directory for compressed (<150 KB) JPEG previews.")] = None,
    milestone_sms: Annotated[str | None, typer.Option("--milestone-sms", help="Optional email-to-SMS address for 10/15 trophy screencaps.")] = None,
    round_email: Annotated[str | None, typer.Option("--round-email", help="Optional email address for every-round pre-fight board+storage screencaps and match summaries.")] = None,
    every_round_sms: Annotated[bool, typer.Option("--every-round-sms", help="Text pre-fight board+storage screencap after every battle (legacy fallback when --round-email is unset).")] = False,
    reassess_every_matches: Annotated[int, typer.Option("--reassess-every-matches", help="Stop cleanly at HOME every N matches to run error/strategy reassessment (0=disabled).")] = 2,
    reassess_every_turns: Annotated[int, typer.Option("--reassess-every-turns", help="Stop cleanly between rounds every N shop turns for reassessment (0=disabled).")] = 30,
    audit_every_matches: Annotated[int, typer.Option("--audit-every-matches", help="Run periodic code-architecture & stale-data audit every N completed runs/matches (0=disabled).")] = 5,
    collect_rewards: Annotated[bool, typer.Option("--collect-rewards/--no-collect-rewards", help="Sweep red-badged Home pages for free/earned chests, gems, and coins between matches.")] = True,
    daily_revenue: Annotated[bool, typer.Option("--daily-revenue/--legacy-rewards", help="Use the full Daily Revenue Engine (Chests, Quests, Endless Riches, Yule, Store, Wild Garden, Relics, Events).")] = True,
    battle_stats: Annotated[str, typer.Option("--battle-stats", help="When to open & OCR Fight Statistics: losses (default), match-end-loss (map-farming fast mode), or all.")] = "losses",
    continue_bonus: Annotated[bool, typer.Option("--continue-bonus/--no-continue-bonus", help="Always tap 'Fight on!' at 15 trophies to play Bonus Rounds for bonus trophies.")] = True,
    battle_speed: Annotated[str | None, typer.Option("--battle-speed", help="Target battle speed to step up to during live fights (e.g. '5.0x', or 'none' to disable).")] = "5.0x",
    allow_trial_hero: Annotated[bool, typer.Option("--allow-trial-hero/--no-allow-trial-hero", help="Allow confirming the free-rotation 'Play' button (never 'Buy hero') on trial hero modals.")] = False,
    web_port: Annotated[int, typer.Option("--web-port", help="Optional port to serve the live Web SSE thought feed during the run (0=disabled).")] = 0,
    config: Annotated[Path, typer.Option("--config", help="Calibration YAML path.")] = DEFAULT_CALIBRATION,
) -> None:
    """Run the Backpack Brawl Bot loop (defaults to --dry-run)."""
    catalog = load_full_catalog()
    resolved_config = config
    if live:
        target_serial = _resolve_live_device(device)
        resolved_config = _resolve_live_calibration(config, target_serial)
    calibration = load_calibration(resolved_config)
    templates = load_templates(DEFAULT_TEMPLATES)
    ocr_fn = build_default_ocr(DEFAULT_TEMPLATES)
    recognizer = BoardRecognizer(
        cal=calibration,
        templates=templates,
        catalog=catalog,
        ocr_fn=ocr_fn,
    )
    runner = BotRunner(catalog=catalog, calibration=calibration, recognizer=recognizer)

    live_srv = None
    if web_port > 0:
        import threading

        from backpack_brawl_bot.api import create_live_feed_server, get_lan_ip

        live_srv = create_live_feed_server(
            host="0.0.0.0", port=web_port, runs_dir=Path("runs"), device_serial=resolve_device_serial(device)
        )
        threading.Thread(target=live_srv.serve_forever, daemon=True).start()
        lan = get_lan_ip()
        typer.echo(f"Live thought feed: http://127.0.0.1:{web_port}/live" + (f" (LAN: http://{lan}:{web_port}/live)" if lan else ""))

    try:
        if live:
            report = runner.run_live(
                device_address=device,
                hero=hero,
                max_matches=max_matches,
                max_turns=max_turns,
                target_win_streak=target_win_streak,
                save_previews_dir=previews_dir,
                milestone_sms_to=milestone_sms,
                every_round_sms=every_round_sms,
                round_email_to=round_email,
                reassess_every_matches=reassess_every_matches,
                reassess_every_turns=reassess_every_turns,
                audit_every_matches=audit_every_matches,
                collect_rewards=collect_rewards,
                daily_revenue=daily_revenue,
                battle_stats_mode=battle_stats,
                continue_bonus_rounds=continue_bonus,
                target_battle_speed=(
                    None
                    if not battle_speed or battle_speed.strip().lower() in ("none", "off", "0")
                    else battle_speed.strip().lower()
                ),
                allow_trial_hero=allow_trial_hero,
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
    finally:
        if live_srv is not None:
            live_srv.shutdown()
            live_srv.server_close()

    typer.echo(
        f"Run complete ({report.mode}): turns={report.turns_executed}, "
        f"matches={report.matches_completed}, wins={report.wins}, "
        f"streak={report.consecutive_wins}/{report.max_win_streak}, "
        f"gestures={report.gestures_count}, reason={report.stop_reason or 'done'}, "
        f"log={report.log_path}"
    )


@app.command("collect-rewards")
def collect_rewards_cmd(
    device: Annotated[str | None, typer.Option("--device", help="ADB device serial/address. Default: BBB_DEVICE env, then config/device.yaml, then emulator-5554.")] = None,
    all_pages: Annotated[bool, typer.Option("--all-pages", help="Check all safe Home reward pages even without a red '!' badge.")] = False,
    max_seconds: Annotated[float, typer.Option("--max-seconds", help="Maximum seconds to spend sweeping Home rewards.")] = 60.0,
    config: Annotated[Path, typer.Option("--config", help="Calibration YAML path.")] = DEFAULT_CALIBRATION,
) -> None:
    """Sweep Home-screen pages on a live device to claim free & earned rewards (zero spend)."""
    from backpack_brawl_bot.automation.controller import MaaAdbController
    from backpack_brawl_bot.automation.rewards import collect_home_rewards

    device = _resolve_live_device(device)
    catalog = load_full_catalog()
    calibration = load_calibration(_resolve_live_calibration(config, device))
    templates = load_templates(DEFAULT_TEMPLATES)
    ocr_fn = build_default_ocr(DEFAULT_TEMPLATES)
    recognizer = BoardRecognizer(
        cal=calibration,
        templates=templates,
        catalog=catalog,
        ocr_fn=ocr_fn,
    )
    ctrl = MaaAdbController(address=device)
    if not ctrl.connect():
        raise typer.BadParameter(f"Failed to connect to ADB device {device}")
    frame = ctrl.screencap()
    res, _ = collect_home_rewards(
        ctrl,
        recognizer,
        frame,
        settle_delay_s=0.65,
        max_sweep_s=max_seconds,
        only_badged=(not all_pages),
    )
    typer.echo(
        f"Home rewards sweep complete: claims={res.claims_made}, "
        f"pages={res.pages_checked}, gestures={res.gestures}, "
        f"elapsed={res.elapsed_s:.1f}s, returned_home={res.returned_home}"
        + (f", skipped={res.skipped_reason}" if res.skipped_reason else "")
    )


@app.command("earn")
def earn_cmd(
    device: Annotated[str | None, typer.Option("--device", help="ADB device serial/address. Default: BBB_DEVICE env, then config/device.yaml, then emulator-5554.")] = None,
    all_surfaces: Annotated[bool, typer.Option("--all-surfaces", help="Sweep all enabled revenue surfaces even if cooldown has not elapsed.")] = False,
    allow_daily_deals: Annotated[bool, typer.Option("--allow-daily-deals/--no-daily-deals", help="Buy coin-priced Daily Deals + Ad-Free 3/3 refresh when coins >= reserve.")] = True,
    allow_garden: Annotated[bool, typer.Option("--allow-garden/--no-garden", help="Harvest, plant, fulfill Visitors, and claim free Flower Market seeds in Wild Garden.")] = True,
    mine_relics: Annotated[bool, typer.Option("--mine-relics/--no-mine-relics", help="Mine earned Pickaxes in Collection -> Relics.")] = True,
    play_events: Annotated[bool, typer.Option("--play-events/--no-play-events", help="Claim free Event Ticket (3h) and play free Merge Madness 2048.")] = True,
    allow_during_continue: Annotated[bool, typer.Option("--allow-during-continue", help="Allow sweeping Home surfaces even when 'Continue' is shown for an active Ranked match.")] = False,
    max_seconds: Annotated[float, typer.Option("--max-seconds", help="Maximum seconds for the daily revenue sweep.")] = 60.0,
    show_plan: Annotated[bool, typer.Option("--show-plan", help="Print Daily Revenue status & Ranked Ladder hero recommendations without touching ADB.")] = False,
    config: Annotated[Path, typer.Option("--config", help="Calibration YAML path.")] = DEFAULT_CALIBRATION,
) -> None:
    """Maximize daily Backpack Brawl revenue (zero real-money, zero gem spend) and show ladder priority."""
    from backpack_brawl_bot.automation.daily_revenue import (
        DailyRevenueConfig,
        collect_daily_revenue,
    )
    from backpack_brawl_bot.automation.revenue_ledger import DailyRevenueState
    from backpack_brawl_bot.solver.ladder_scheduler import load_owned_heroes, recommend_ladder_hero

    ledger_path = Path("runs/daily_revenue_state.json")
    if show_plan:
        ledger = DailyRevenueState.load(ledger_path)
        owned = load_owned_heroes(Path("data/unlocked_heroes.json"))
        recs = recommend_ladder_hero(owned, ledger.active_quests, preferred_hero="ronan")
        typer.echo(
            f"Daily Revenue ({ledger.day_key}): +{ledger.coins_earned_today} coins, "
            f"+{ledger.gems_earned_today} gems, {ledger.chests_opened_today} chests, "
            f"{ledger.daily_deals_bought_today} deals, {ledger.garden_harvests_today} garden harvests, "
            f"{ledger.pickaxes_spent_today} pickaxes mined"
        )
        if ledger.active_quests:
            typer.echo(f"Active Quests ({len(ledger.active_quests)}):")
            for q in ledger.active_quests:
                typer.echo(f"  - {q.objective} ({q.progress}/{q.target}, +{q.xp_reward} XP)")
        typer.echo("Ranked Ladder + Quest Hero Priority:")
        for r in recs[:5]:
            typer.echo(f"  - {r.hero.title()} (score={r.score}, lvl={r.level}, elo={r.rating}): {r.reason}")
        return

    from backpack_brawl_bot.automation.controller import MaaAdbController

    device = _resolve_live_device(device)
    catalog = load_full_catalog()
    calibration = load_calibration(_resolve_live_calibration(config, device))
    templates = load_templates(DEFAULT_TEMPLATES)
    ocr_fn = build_default_ocr(DEFAULT_TEMPLATES)
    recognizer = BoardRecognizer(
        cal=calibration,
        templates=templates,
        catalog=catalog,
        ocr_fn=ocr_fn,
    )
    ctrl = MaaAdbController(address=device)
    if not ctrl.connect():
        raise typer.BadParameter(f"Failed to connect to ADB device {device}")
    frame = ctrl.screencap()
    rev_cfg = DailyRevenueConfig(
        allow_daily_deals_coins=allow_daily_deals,
        allow_wild_garden=allow_garden,
        allow_relic_mining=mine_relics,
        allow_events_free_ticket=play_events,
        allow_merge_madness=play_events,
        max_sweep_s=max_seconds,
        ledger_path=ledger_path,
    )
    res, _, ledger = collect_daily_revenue(
        ctrl,
        recognizer,
        frame,
        config=rev_cfg,
        force_all=all_surfaces,
        allow_during_continue=allow_during_continue,
    )
    typer.echo(
        f"Daily revenue sweep complete: claims={res.claims_made}, "
        f"coins={res.coins_delta:+d}, gems={res.gems_delta:+d}, "
        f"chests={res.chests_opened}, deals={res.daily_deals_bought}, "
        f"garden={res.garden_actions}, relics={res.relic_mines}, "
        f"tickets={res.event_tickets_claimed}, merge_moves={res.merge_moves_played}, "
        f"surfaces={res.surfaces_run}, elapsed={res.elapsed_s:.1f}s, returned_home={res.returned_home}"
        + (f", skipped={res.skipped_reason}" if res.skipped_reason else "")
    )
    owned = load_owned_heroes(Path("data/unlocked_heroes.json"))
    recs = recommend_ladder_hero(owned, ledger.active_quests, preferred_hero="ronan")
    if recs:
        typer.echo(f"Recommended next Ranked hero: {recs[0].hero.title()} ({recs[0].reason})")


@app.command("merge-madness")
def merge_madness_cmd(
    device: Annotated[str | None, typer.Option("--device", help="ADB device serial/address. Default: BBB_DEVICE env, then config/device.yaml, then emulator-5554.")] = None,
    target_score: Annotated[int, typer.Option("--target-score", help="Top reward milestone score (default 135000).")] = 135_000,
    leaderboard: Annotated[bool, typer.Option("--leaderboard/--no-leaderboard", help="Play until achieving Rank #1 on the event leaderboard.")] = False,
    min_best_score: Annotated[int, typer.Option("--min-best-score", help="Minimum single-run best score target in leaderboard mode.")] = 0,
    theme: Annotated[str | None, typer.Option("--theme", help="Optional Merge Madness theme slug (e.g. ratapocalypse) for isolated tile templates.")] = None,
    time_ratio: Annotated[float, typer.Option("--time-ratio", help="Search time budget ratio for SOTA 2048EndgameTablebase (default 0.5).")] = 0.5,
    max_runs: Annotated[int, typer.Option("--max-runs", help="Maximum Merge Madness runs before stopping.")] = 8,
    max_minutes: Annotated[float, typer.Option("--max-minutes", help="Time limit in minutes.")] = 90.0,
    previews_dir: Annotated[Path | None, typer.Option("--previews-dir", help="Optional folder for progress & reward screenshots.")] = None,
    config: Annotated[Path, typer.Option("--config", help="Calibration YAML path.")] = DEFAULT_CALIBRATION,
) -> None:
    """Play Merge Madness with SOTA 2048 AI until all event rewards or Leaderboard Rank #1 are achieved."""
    import time

    from backpack_brawl_bot.automation.controller import MaaAdbController
    from backpack_brawl_bot.automation.merge_madness_runner import (
        run_merge_madness_until_all_rewards,
    )

    device = _resolve_live_device(device)
    catalog = load_full_catalog()
    calibration = load_calibration(_resolve_live_calibration(config, device))
    templates = load_templates(DEFAULT_TEMPLATES)
    ocr_fn = build_default_ocr(DEFAULT_TEMPLATES)
    recognizer = BoardRecognizer(
        cal=calibration,
        templates=templates,
        catalog=catalog,
        ocr_fn=ocr_fn,
    )
    ctrl = MaaAdbController(address=device)
    if not ctrl.connect():
        raise typer.BadParameter(f"Failed to connect to ADB device {device}")
    log_path = Path("runs") / f"merge_madness_{int(time.time())}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rep = run_merge_madness_until_all_rewards(
        ctrl,
        recognizer,
        target_score=target_score,
        max_runs=max_runs,
        max_total_minutes=max_minutes,
        save_dir=previews_dir,
        log_path=log_path,
        leaderboard_mode=leaderboard,
        min_best_score=min_best_score,
        theme=theme,
        time_ratio=time_ratio,
    )
    typer.echo(
        f"Merge Madness complete: engine={rep.solver_engine}, runs={rep.runs_completed}, moves={rep.total_moves}, "
        f"scores={rep.run_scores}, best={rep.best_run_score}, rank={rep.leaderboard_rank}, "
        f"top1={rep.leaderboard_top_score}, gems={rep.gems_start}->{rep.gems_end}, "
        f"cum={rep.cumulative_score}/{rep.target_score}, "
        f"rewards_claimed={rep.rewards_claimed_taps}, all_done={rep.all_rewards_collected}, "
        f"returned_home={rep.returned_home}, elapsed={rep.elapsed_s:.1f}s, reason={rep.stop_reason}, log={log_path}"
    )


@app.command("backpack-blitz")
def backpack_blitz_cmd(
    device: Annotated[str | None, typer.Option("--device", help="ADB device serial/address. Default: BBB_DEVICE env, then config/device.yaml, then emulator-5554.")] = None,
    target_score: Annotated[int, typer.Option("--target-score", help="Event Chest milestone cumulative score (default 1500000).")] = 1_500_000,
    target_single_score: Annotated[int, typer.Option("--target-single-score", help="Optional single-run high score target (e.g. 300001 for Leaderboard #1; 0=disabled).")] = 0,
    max_runs: Annotated[int, typer.Option("--max-runs", help="Maximum Backpack Blitz runs before stopping.")] = 45,
    max_minutes: Annotated[float, typer.Option("--max-minutes", help="Time limit in minutes.")] = 90.0,
    disjoint_batch: Annotated[int, typer.Option("--disjoint-batch", help="Non-conflicting swaps fired per frame (1..4).")] = 3,
    swipe_ms: Annotated[int, typer.Option("--swipe-ms", help="Maatouch swipe duration in milliseconds (default 30).")] = 30,
    previews_dir: Annotated[Path | None, typer.Option("--previews-dir", help="Optional folder for diagnostic & reward screenshots.")] = None,
    config: Annotated[Path, typer.Option("--config", help="Calibration YAML path.")] = DEFAULT_CALIBRATION,
) -> None:
    """Play Backpack Blitz with low-latency H.264 vision + Maatouch swipes until the Event Chest or high-score target is earned."""
    import time

    from maa.define import MaaAdbScreencapMethodEnum

    from backpack_brawl_bot.automation.backpack_blitz_runner import (
        run_backpack_blitz_until_event_chest,
    )
    from backpack_brawl_bot.automation.controller import MaaAdbController

    device = _resolve_live_device(device)
    catalog = load_full_catalog()
    calibration = load_calibration(_resolve_live_calibration(config, device))
    templates = load_templates(DEFAULT_TEMPLATES)
    ocr_fn = build_default_ocr(DEFAULT_TEMPLATES)
    recognizer = BoardRecognizer(
        cal=calibration,
        templates=templates,
        catalog=catalog,
        ocr_fn=ocr_fn,
    )
    ctrl = MaaAdbController(
        address=device,
        screencap_methods=MaaAdbScreencapMethodEnum.Encode,
    )
    if not ctrl.connect():
        raise typer.BadParameter(f"Failed to connect to ADB device {device}")
    log_path = Path("runs") / f"backpack_blitz_{int(time.time())}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rep = run_backpack_blitz_until_event_chest(
        ctrl,
        recognizer,
        device_serial=device,
        target_score=target_score,
        target_single_score=target_single_score,
        max_runs=max_runs,
        max_total_minutes=max_minutes,
        disjoint_batch=disjoint_batch,
        swipe_duration_ms=swipe_ms,
        save_dir=previews_dir,
        log_path=log_path,
    )
    typer.echo(
        f"Backpack Blitz complete: runs={rep.runs_completed}, moves={rep.total_moves}, "
        f"scores={rep.run_scores}, best={rep.best_run_score}, cum={rep.cumulative_score}/{rep.target_score}, "
        f"rewards_claimed={rep.rewards_claimed_taps}, chest_earned={rep.event_chest_earned}, "
        f"gems={rep.gem_baseline}->{rep.gem_final}, tickets={rep.tickets_start}->{rep.tickets_end}, "
        f"returned_home={rep.returned_home}, elapsed={rep.elapsed_s:.1f}s, reason={rep.stop_reason}, log={log_path}"
    )


@app.command()
def reassess(
    log_path: Annotated[Path, typer.Argument(help="Path to a run_*.jsonl file.")],
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Optional JSON output path.")] = None,
) -> None:
    """Summarize errors, shop efficiency, and combat bottlenecks from a run JSONL log."""
    from backpack_brawl_bot.automation.reassessment import (
        build_reassessment_report,
        save_reassessment_report,
    )

    rep = build_reassessment_report(log_path, stop_reason="cli_reassess")
    typer.echo(rep.format_summary())
    if json_out is not None:
        save_reassessment_report(rep, json_out)
        typer.echo(f"Wrote reassessment report to {json_out}")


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
            f"15-0={report.strategy_a.perfect_run_rate * 100:.1f}% | "
            f"r1-r5={report.strategy_a.r1_r5_win_rate * 100:.1f}% | "
            f"avg_trophies={report.strategy_a.avg_trophies:.2f} | "
            f"round_wr={report.strategy_a.avg_round_win_rate * 100:.1f}% | "
            f"stars={report.strategy_a.avg_star_hits:.2f} | "
            f"crafts={report.strategy_a.avg_crafts:.2f} | "
            f"time={report.strategy_a.elapsed_s:.2f}s"
        )
        typer.echo(
            f"  Greedy:  win_rate={report.strategy_b.match_win_rate * 100:.1f}% | "
            f"15-0={report.strategy_b.perfect_run_rate * 100:.1f}% | "
            f"r1-r5={report.strategy_b.r1_r5_win_rate * 100:.1f}% | "
            f"avg_trophies={report.strategy_b.avg_trophies:.2f} | "
            f"round_wr={report.strategy_b.avg_round_win_rate * 100:.1f}% | "
            f"stars={report.strategy_b.avg_star_hits:.2f} | "
            f"crafts={report.strategy_b.avg_crafts:.2f} | "
            f"time={report.strategy_b.elapsed_s:.2f}s"
        )
        typer.echo(
            f"  Delta (CP-SAT - Greedy): trophies={report.trophy_delta:+.2f} | "
            f"match_wr={report.match_win_rate_delta * 100:+.1f}pp | "
            f"15-0={report.perfect_run_rate_delta * 100:+.1f}pp | "
            f"r1-r5={report.r1_r5_win_rate_delta * 100:+.1f}pp | "
            f"round_wr={report.round_win_rate_delta * 100:+.1f}pp | "
            f"stars={report.star_hits_delta:+.2f} | "
            f"crafts={report.crafts_delta:+.2f}"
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
def optimize(
    hero: Annotated[str, typer.Option("--hero", help="Hero name or id (e.g. enoch, ronan).")] = "enoch",
    rank: Annotated[str, typer.Option("--rank", help="Opponent rank tier (bronze..legendary).")] = "heroic",
    matches: Annotated[int, typer.Option("--matches", help="Matches per evaluation.")] = 60,
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 42,
    max_evals: Annotated[int, typer.Option("--max-evals", help="Maximum hill-climb evaluations.")] = 12,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Optional path to save JSON result.")] = None,
) -> None:
    """Run deterministic paired-seed hill-climb over StrategyConfig."""
    result = optimize_strategy(
        hero=hero,
        rank=rank,
        n_matches=matches,
        base_seed=seed,
        max_evals=max_evals,
    )
    ba = result.before_after
    typer.echo(
        f"Optimize ({result.hero} @ {result.rank}, n={result.n_matches}, "
        f"evals={result.evaluations}, seed={result.base_seed}) in {result.elapsed_s:.2f}s:"
    )
    typer.echo(
        f"  Baseline: win_rate={ba.strategy_b.match_win_rate * 100:.1f}% | "
        f"15-0={ba.strategy_b.perfect_run_rate * 100:.1f}% | "
        f"r1-r5={ba.strategy_b.r1_r5_win_rate * 100:.1f}% | "
        f"avg_trophies={ba.strategy_b.avg_trophies:.2f}"
    )
    typer.echo(
        f"  Best:     win_rate={ba.strategy_a.match_win_rate * 100:.1f}% | "
        f"15-0={ba.strategy_a.perfect_run_rate * 100:.1f}% | "
        f"r1-r5={ba.strategy_a.r1_r5_win_rate * 100:.1f}% | "
        f"avg_trophies={ba.strategy_a.avg_trophies:.2f}"
    )
    typer.echo(
        f"  Delta:    match_wr={ba.match_win_rate_delta * 100:+.1f}pp | "
        f"15-0={ba.perfect_run_rate_delta * 100:+.1f}pp | "
        f"r1-r5={ba.r1_r5_win_rate_delta * 100:+.1f}pp | "
        f"trophies={ba.trophy_delta:+.2f}"
    )
    cfg = result.best_config
    typer.echo(
        f"  Best params: target_bag_cells={cfg.target_bag_cells}, "
        f"bag_priority_until_round={cfg.bag_priority_until_round}, "
        f"max_stamina_ratio={cfg.max_stamina_ratio}, "
        f"stamina_overdraft_penalty={cfg.stamina_overdraft_penalty}, "
        f"max_rerolls_per_round={cfg.max_rerolls_per_round}, "
        f"enable_sell_weak={cfg.enable_sell_weak}, "
        f"cpsat_every_n_rounds={cfg.cpsat_every_n_rounds}"
    )
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(result.model_dump(), indent=2), encoding="utf-8")
        typer.echo(f"Wrote optimization report to {json_out}")


@app.command("sweep-heroes")
def sweep_heroes(
    rank: Annotated[str, typer.Option("--rank", help="Opponent rank tier (bronze..legendary).")] = "heroic",
    matches: Annotated[int, typer.Option("--matches", help="Matches per hero.")] = 30,
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 42,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Optional path to save JSON report.")] = None,
) -> None:
    """Simulate all 10 unlocked heroes using real levels from unlocked_heroes.json."""
    engine = VirtualMatchEngine()
    reports = sweep_all_heroes(rank=rank, n_matches=matches, base_seed=seed, engine=engine)
    typer.echo(f"Hero Sweep (@ {rank}, n={matches}/hero, seed={seed}):")
    for rep in reports:
        hdef = engine.heroes.get(rep.hero)
        lvl = getattr(hdef, "level", "?") if hdef is not None else "?"
        typer.echo(
            f"  {rep.hero:<11} (lvl {lvl:>2}): wr={rep.match_win_rate * 100:5.1f}% | "
            f"15-0={rep.perfect_run_rate * 100:4.1f}% | "
            f"r1-r5={rep.r1_r5_win_rate * 100:5.1f}% | "
            f"trophies={rep.avg_trophies:5.2f} | "
            f"stars={rep.avg_star_hits:4.2f} | "
            f"crafts={rep.avg_crafts:4.2f}"
        )
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps([r.model_dump() for r in reports], indent=2),
            encoding="utf-8",
        )
        typer.echo(f"Wrote hero sweep report to {json_out}")


@app.command()
def replay(
    snapshot: Annotated[Path, typer.Argument(help="Path to a saved PersistentBoardTracker JSON (*_state.json).")],
    rank: Annotated[str, typer.Option("--rank", help="Opponent rank tier (bronze..legendary).")] = "heroic",
    matches: Annotated[int, typer.Option("--matches", help="Number of ghost combats to replay.")] = 20,
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 42,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Optional path to save JSON report.")] = None,
) -> None:
    """Replay a saved board tracker snapshot against rank ghosts and diagnose failures."""
    if not snapshot.exists():
        raise typer.BadParameter(f"Snapshot file not found: {snapshot}")
    rep = replay_tracker_snapshot(snapshot, rank=rank, n_matches=matches, seed=seed)
    typer.echo(
        f"Replay ({rep.hero} @ {rep.rank} R{rep.round_num}, {rep.placed_count} items, "
        f"{rep.unlocked_cells} cells, n={rep.n_matches}) in {rep.elapsed_s:.2f}s:"
    )
    typer.echo(
        f"  Original:  wr={rep.original_win_rate * 100:.1f}% | "
        f"stars={rep.original_avg_star_hits:.2f} | "
        f"starved={rep.original_avg_starved_ticks:.2f} | "
        f"dps={rep.original_cpstat.estimated_dps:.2f}"
    )
    typer.echo(
        f"  CP-SAT:    wr={rep.optimized_win_rate * 100:.1f}% ({rep.win_rate_delta * 100:+.1f}pp) | "
        f"stars={rep.optimized_avg_star_hits:.2f} ({rep.star_hits_delta:+.2f}) | "
        f"starved={rep.optimized_avg_starved_ticks:.2f} | "
        f"dps={rep.optimized_cpstat.estimated_dps:.2f} ({rep.dps_delta:+.2f})"
    )
    typer.echo(f"  Diagnosis: {rep.diagnosis}")
    for reason in rep.diagnosis_reasons:
        typer.echo(f"    - {reason}")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(rep.model_dump(), indent=2), encoding="utf-8")
        typer.echo(f"Wrote replay report to {json_out}")


@app.command(name="audit")
def audit_cmd(
    audits_dir: Annotated[Path, typer.Option("--out-dir", help="Directory for periodic audit JSON/Markdown reports.")] = Path("runs/audits"),
    fail_on_issues: Annotated[bool, typer.Option("--fail-on-issues", help="Exit non-zero if any blocking data or policy issue is detected.")] = False,
) -> None:
    """Run deterministic code-architecture, catalog accuracy, cache, and policy audit."""
    from backpack_brawl_bot.automation.architecture_audit import (
        run_architecture_and_data_audit,
        save_architecture_audit,
    )

    rep = run_architecture_and_data_audit()
    json_path, md_path = save_architecture_audit(rep, audits_dir=audits_dir)
    typer.echo(rep.to_markdown())
    typer.echo(f"Saved: {json_path} & {md_path}")
    if fail_on_issues and not rep.healthy:
        raise typer.Exit(code=1)


@app.command(name="calibrate-sim")
def calibrate_sim(
    hero: Annotated[str, typer.Option("--hero", help="Hero to calibrate from live runs.")] = "ronan",
    rank: Annotated[str, typer.Option("--rank", help="Rank tier for live-noise sim validation.")] = "emerald",
    matches: Annotated[int, typer.Option("--matches", help="Number of validation matches per sim condition.")] = 12,
    runs_dir: Annotated[Path, typer.Option("--runs-dir", help="Directory containing live run_*.jsonl logs.")] = Path("runs"),
    include_active: Annotated[bool, typer.Option("--include-active", help="Also include recently modified active logs.")] = False,
    min_bot_version: Annotated[str, typer.Option("--min-bot-version", help="Minimum bot semver included in live calibration.")] = "0.9.19",
) -> None:
    """Mine live runs into round-normalized calibration feedback JSON and validate strategy."""
    from backpack_brawl_bot.sim.telemetry import run_closed_loop_calibration

    res = run_closed_loop_calibration(
        runs_dir=runs_dir,
        hero=hero,
        rank=rank,
        n_matches=matches,
        include_active=include_active,
        min_bot_version=min_bot_version,
    )
    fb = res["feedback"]
    clean = res["sim_clean"]
    noisy = res["sim_live_noise"]
    typer.echo(
        f"Live Telemetry ({hero}): runs={fb['runs_analyzed']} shops={fb['shop_turns']} "
        f"battles={fb['battles_observed']} round_wr={fb['live_round_win_rate'] * 100:.1f}% "
        f"bounce_rate={fb['live_placement_failure_rate'] * 100:.1f}% "
        f"cell_util={fb['avg_cell_utilization'] * 100:.1f}% "
        f"item_deltas={len(fb['item_score_deltas'])}"
    )
    typer.echo(
        f"Sim Clean ({rank}): wr={clean['match_win_rate'] * 100:.1f}% | "
        f"avg_trophies={clean['avg_trophies']:.2f}"
    )
    typer.echo(
        f"Sim Live-Noise ({noisy['live_placement_failure_rate'] * 100:.1f}% bounce): "
        f"wr={noisy['match_win_rate'] * 100:.1f}% | avg_trophies={noisy['avg_trophies']:.2f}"
    )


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


@app.command()
def watch(
    web: Annotated[bool, typer.Option("--web", help="Serve the live Web SSE dashboard instead of terminal tail.")] = False,
    host: Annotated[str, typer.Option("--host", help="Bind host for --web (0.0.0.0 allows phone access on LAN).")] = "0.0.0.0",
    port: Annotated[int, typer.Option("--port", help="Bind TCP port for --web.")] = 8765,
    open_browser: Annotated[bool, typer.Option("--open", help="Open the live web feed in the default browser (with --web).")] = False,
    device: Annotated[str | None, typer.Option("--device", help="ADB device serial for --web screen preview (defaults to BBB_DEVICE / config/device.yaml).")] = None,
    file: Annotated[Path | None, typer.Option("--file", help="Explicit JSONL file to watch (defaults to newest live_thoughts or run log).")] = None,
    runs_dir: Annotated[Path, typer.Option("--runs-dir", help="Runs directory to auto-discover live feeds.")] = Path("runs"),
    tail: Annotated[int, typer.Option("--tail", help="Initial history lines to display.")] = 30,
    tags: Annotated[str | None, typer.Option("--tags", help="Comma-separated tag filter (e.g. BUY,OFFER,BANISH,STATS).")] = None,
    no_color: Annotated[bool, typer.Option("--no-color", help="Disable ANSI color output in terminal mode.")] = False,
    once: Annotated[bool, typer.Option("--once", help="Print the latest snapshot and exit (terminal mode only).")] = False,
) -> None:
    """Watch the live bot thought feed in the terminal (default) or via Web SSE (--web)."""
    import time
    import webbrowser

    from backpack_brawl_bot.api import create_live_feed_server, get_lan_ip
    from backpack_brawl_bot.automation.thought_feed import (
        format_thought_line,
        parse_feed_line,
        read_tail_thoughts,
        resolve_live_feed_path,
    )

    if web:
        server = create_live_feed_server(
            host=host,
            port=port,
            runs_dir=runs_dir,
            explicit_file=file,
            device_serial=resolve_device_serial(device),
        )
        _, bound_port = server.server_address[:2]
        local_url = f"http://127.0.0.1:{bound_port}/live"
        lan_ip = get_lan_ip() if host in ("0.0.0.0", "") else host
        typer.echo(f"Live Thought Feed (Web SSE): {local_url}")
        if lan_ip and lan_ip not in ("127.0.0.1", "0.0.0.0"):
            typer.echo(f"Phone / LAN URL:            http://{lan_ip}:{bound_port}/live")
        if open_browser:
            webbrowser.open(local_url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            typer.echo("Stopping live thought feed...")
        finally:
            server.server_close()
        return

    allowed_tags = (
        {t.strip().upper() for t in tags.split(",") if t.strip()} if tags else None
    )
    use_ansi = (not no_color) and sys.stdout.isatty()
    active_path: Path | None = None
    offset = 0

    try:
        while True:
            target = resolve_live_feed_path(runs_dir, file)
            if target != active_path:
                active_path = target
                offset = 0
                if active_path is None:
                    typer.echo("Waiting for live_thoughts.jsonl or run_*.jsonl in runs/ ...")
                    if once:
                        return
                else:
                    typer.echo(f"--- Watching {active_path} (Ctrl+C to stop) ---")
                    if active_path.exists():
                        items, offset = read_tail_thoughts(
                            active_path, limit=tail, allowed_tags=allowed_tags
                        )
                        for ev in items:
                            typer.echo(format_thought_line(ev, ansi=use_ansi))
                    if once:
                        return
            elif active_path is not None and active_path.exists():
                size = active_path.stat().st_size
                if size < offset:
                    offset = 0
                if size > offset:
                    with active_path.open("r", encoding="utf-8", errors="replace") as fh:
                        fh.seek(offset)
                        for raw in fh:
                            ev = parse_feed_line(raw)
                            if ev is None:
                                continue
                            if allowed_tags and str(ev.get("tag", "")).upper() not in allowed_tags:
                                continue
                            typer.echo(format_thought_line(ev, ansi=use_ansi))
                        offset = fh.tell()
            time.sleep(0.25)
    except KeyboardInterrupt:
        typer.echo("Stopped watching.")


@app.command("build-catalog")
def build_catalog(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output path for compiled catalog JSON."),
    ] = None,
) -> None:
    """Compile catalog JSON sources and synergy mechanics into data/catalog_compiled.json."""
    import time

    from backpack_brawl_bot.models.catalog_compiler import (
        DEFAULT_COMPILED_CATALOG_PATH,
        compile_catalog_artifact,
    )

    t0 = time.perf_counter()
    artifact = compile_catalog_artifact(output_path=output)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    counts = artifact["counts"]
    out_path = output or DEFAULT_COMPILED_CATALOG_PATH
    typer.echo(
        f"Compiled catalog -> {out_path} | "
        f"items={counts['items']} recipes={counts['recipes']} "
        f"multi_recipes={counts['multi_recipes']} "
        f"synergy_enriched={counts['synergy_enriched_items']} "
        f"schema=v{artifact['schema_version']} "
        f"elapsed={elapsed_ms:.1f}ms"
    )


def _parse_csv_option(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(tok.strip().lower() for tok in raw.split(",") if tok.strip())


def _emit_synergy_output(text: str, out: Path | None) -> None:
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        typer.echo(f"Wrote output to {out}")
    else:
        typer.echo(text)


@app.command("assess-item")
def assess_item_cmd(
    item_id: Annotated[str, typer.Argument(help="Item ID slug to assess (e.g. blinding_halo, nutmeg).")],
    hero: Annotated[str | None, typer.Option("--hero", help="Hero context (e.g. maximus, sage, skara).")] = None,
    board: Annotated[str | None, typer.Option("--board", help="Comma-separated current board item IDs.")] = None,
    relic: Annotated[str | None, typer.Option("--relic", help="Locked Round-5 Relic ID.")] = None,
    unique: Annotated[str | None, typer.Option("--unique", help="Locked Round-8 Unique ID.")] = None,
    unlocked_relics: Annotated[
        str | None,
        typer.Option("--unlocked-relics", help="Optional comma-separated list of unlocked Relic IDs."),
    ] = None,
    owned_heroes: Annotated[
        bool,
        typer.Option("--owned-heroes", help="Restrict Relics to Nick's 10 owned heroes + baseline Relics."),
    ] = False,
    account_relics: Annotated[
        bool,
        typer.Option("--account-relics", help="Restrict Relics to the live S8+ audited pool in data/unlocked_relics.json."),
    ] = False,
    fmt: Annotated[str, typer.Option("--format", help="Output format: md or json.")] = "md",
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Optional output file path.")] = None,
) -> None:
    """Assess an item's Season 8 Strengths, Synergies, Weaknesses, and Counter Exposure."""
    from backpack_brawl_bot.synergy_engine import (
        OWNED_HEROES,
        assess_item,
        format_item_assessment_md,
        load_account_unlocked_relics,
        to_json_str,
    )

    fmt_low = fmt.strip().lower()
    if fmt_low not in ("md", "json"):
        raise typer.BadParameter("--format must be 'md' or 'json'.")

    eff_relics = _parse_csv_option(unlocked_relics) if unlocked_relics else None
    if account_relics:
        acct = load_account_unlocked_relics()
        if acct is None:
            raise typer.BadParameter("data/unlocked_relics.json not found or empty.")
        eff_relics = tuple(sorted(acct if eff_relics is None else (set(eff_relics) & set(acct))))

    try:
        res = assess_item(
            item_id,
            hero=hero,
            board_items=_parse_csv_option(board),
            locked_relic=relic,
            locked_unique=unique,
            unlocked_relics=eff_relics,
            owned_heroes=OWNED_HEROES if owned_heroes else None,
        )
    except (KeyError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    text = to_json_str(res) if fmt_low == "json" else format_item_assessment_md(res)
    _emit_synergy_output(text, out)


@app.command("assess-board")
def assess_board_cmd(
    hero: Annotated[str, typer.Option("--hero", help="Hero slug (e.g. ronan, enoch, skara).")],
    items: Annotated[str, typer.Option("--items", help="Comma-separated item IDs on the board.")],
    round_num: Annotated[int | None, typer.Option("--round", help="Optional match round number.")] = None,
    unlocked_relics: Annotated[
        str | None,
        typer.Option("--unlocked-relics", help="Optional comma-separated list of unlocked Relic IDs."),
    ] = None,
    owned_heroes: Annotated[
        bool,
        typer.Option("--owned-heroes", help="Restrict Relics to Nick's 10 owned heroes + baseline Relics."),
    ] = False,
    account_relics: Annotated[
        bool,
        typer.Option("--account-relics", help="Restrict Relics to the live S8+ audited pool in data/unlocked_relics.json."),
    ] = False,
    fmt: Annotated[str, typer.Option("--format", help="Output format: md or json.")] = "md",
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Optional output file path.")] = None,
) -> None:
    """Assess a board's Season 8 legality, 10-axis radar, active/missed synergies, and Top-5 upgrades."""
    from backpack_brawl_bot.synergy_engine import (
        OWNED_HEROES,
        assess_board,
        format_board_assessment_md,
        load_account_unlocked_relics,
        to_json_str,
    )

    fmt_low = fmt.strip().lower()
    if fmt_low not in ("md", "json"):
        raise typer.BadParameter("--format must be 'md' or 'json'.")

    parsed_items = _parse_csv_option(items)
    if not parsed_items:
        raise typer.BadParameter("--items must contain at least one item ID.")

    eff_relics = _parse_csv_option(unlocked_relics) if unlocked_relics else None
    if account_relics:
        acct = load_account_unlocked_relics()
        if acct is None:
            raise typer.BadParameter("data/unlocked_relics.json not found or empty.")
        eff_relics = tuple(sorted(acct if eff_relics is None else (set(eff_relics) & set(acct))))

    res = assess_board(
        hero,
        parsed_items,
        round_num=round_num,
        unlocked_relics=eff_relics,
        owned_heroes=OWNED_HEROES if owned_heroes else None,
    )
    text = to_json_str(res) if fmt_low == "json" else format_board_assessment_md(res)
    _emit_synergy_output(text, out)


@app.command("synergy-matrix")
def synergy_matrix_cmd(
    hero: Annotated[str, typer.Option("--hero", help="Hero slug (or 'all' for all 19 heroes).")],
    top: Annotated[int, typer.Option("--top", help="Number of top legal (Relic, Round-8 Unique) pairs to show.")] = 20,
    unlocked_relics: Annotated[
        str | None,
        typer.Option("--unlocked-relics", help="Optional comma-separated list of unlocked Relic IDs."),
    ] = None,
    owned_heroes: Annotated[
        bool,
        typer.Option("--owned-heroes", help="Restrict Relics to Nick's 10 owned heroes + baseline Relics."),
    ] = False,
    account_relics: Annotated[
        bool,
        typer.Option("--account-relics", help="Restrict Relics to the live S8+ audited pool in data/unlocked_relics.json."),
    ] = False,
    fmt: Annotated[str, typer.Option("--format", help="Output format: md or json.")] = "md",
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Optional output file path.")] = None,
) -> None:
    """Export ranked Season 8 legal (Relic, Round-8 Unique) pairings conditioned on Starting Hero Bag(s)."""
    from backpack_brawl_bot.synergy_engine import (
        ALL_HEROES,
        OWNED_HEROES,
        build_hero_relic_unique_matrix,
        format_synergy_matrix_md,
        get_hero_archetypes,
        load_account_unlocked_relics,
        to_json_str,
    )

    fmt_low = fmt.strip().lower()
    if fmt_low not in ("md", "json"):
        raise typer.BadParameter("--format must be 'md' or 'json'.")
    if top < 1:
        raise typer.BadParameter("--top must be >= 1.")

    unlocked_t = _parse_csv_option(unlocked_relics) if unlocked_relics else None
    if account_relics:
        acct = load_account_unlocked_relics()
        if acct is None:
            raise typer.BadParameter("data/unlocked_relics.json not found or empty.")
        unlocked_t = tuple(sorted(acct if unlocked_t is None else (set(unlocked_t) & set(acct))))
    owned_t = OWNED_HEROES if owned_heroes else None
    hero_low = hero.strip().lower()

    if hero_low == "all":
        target_heroes = OWNED_HEROES if owned_heroes else ALL_HEROES
        if fmt_low == "json":
            payload = {
                h: [
                    p.model_dump()
                    for p in build_hero_relic_unique_matrix(
                        h, unlocked_relics=unlocked_t, owned_heroes=owned_t
                    )[:top]
                ]
                for h in target_heroes
            }
            _emit_synergy_output(to_json_str(payload), out)
            return
        sections = [
            format_synergy_matrix_md(
                h,
                build_hero_relic_unique_matrix(
                    h, unlocked_relics=unlocked_t, owned_heroes=owned_t
                ),
                top=top,
                archetypes=get_hero_archetypes(h),
            )
            for h in target_heroes
        ]
        _emit_synergy_output("\n\n---\n\n".join(sections), out)
        return

    try:
        pairs = build_hero_relic_unique_matrix(
            hero, unlocked_relics=unlocked_t, owned_heroes=owned_t
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if fmt_low == "json":
        payload_single = {
            "hero": hero_low,
            "total_legal_pairs": len(pairs),
            "archetypes": [a.model_dump() for a in get_hero_archetypes(hero)],
            "top_pairs": [p.model_dump() for p in pairs[:top]],
        }
        text = to_json_str(payload_single)
    else:
        text = format_synergy_matrix_md(
            hero, pairs, top=top, archetypes=get_hero_archetypes(hero)
        )
    _emit_synergy_output(text, out)


@app.command("register-unlock")
def register_unlock_cmd(
    items: Annotated[
        list[str],
        typer.Argument(help="One or more newly unlocked item or Relic IDs/names."),
    ],
    level: Annotated[int | None, typer.Option("--level", help="Optional item/relic level.")] = None,
    recalc: Annotated[
        bool,
        typer.Option("--recalc/--no-recalc", help="Recompile catalog & recalculate synergies after registration."),
    ] = True,
) -> None:
    """Register newly unlocked item(s)/Relic(s) to the account database and recalculate synergies."""
    from backpack_brawl_bot.models.collection_registry import get_collection_registry

    reg = get_collection_registry()
    changed_any = False
    for raw_name in items:
        res = reg.register_observed_item(
            raw_name,
            level=level,
            source="cli_register_unlock",
            recalculate=False,
        )
        if res.kind == "ignored":
            typer.echo(f"[ignored] '{raw_name}' not found in compiled catalog")
            continue
        status = "NEW" if res.was_new else ("LEVEL_UP" if res.level_updated else "already_unlocked")
        typer.echo(f"[{status}] {res.kind}: {res.item_name} ({res.item_id}, level={res.level})")
        if res.changed:
            changed_any = True

    if recalc and (changed_any or reg.has_pending_recalculation):
        rep = reg.recalculate_if_needed(force=True)
        if rep is not None:
            typer.echo(
                f"Recalculated DB & synergies in {rep.elapsed_ms:.0f}ms | "
                f"items={rep.catalog_items} recipes={rep.catalog_recipes}+{rep.catalog_multi_recipes} | "
                f"account={rep.unlocked_relics_count} relics, {rep.unlocked_items_count} items | "
                f"graph={rep.graph_nodes} nodes, {rep.graph_edges} edges"
            )
            if rep.top_pair_changes:
                for h, (rid, uid) in sorted(rep.top_pair_changes.items()):
                    typer.echo(f"  #1 pair changed [{h}]: {rid} + {uid}")
