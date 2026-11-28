"""Tests for MaaFramework automation, DryRunController, BotRunner, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from maa.resource import Resource
from typer.testing import CliRunner

from backpack_brawl_bot.automation.actions import (
    BackpackMenuAction,
    BackpackShopTurnAction,
    BackpackStateRecognition,
)
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.runner import BotRunner
from backpack_brawl_bot.cli import app
from backpack_brawl_bot.models import load_catalog
from backpack_brawl_bot.vision import BoardRecognizer, load_calibration, load_templates


def test_maa_resource_loads_ranked_loop_and_registers_custom_handlers() -> None:
    resource = Resource()
    job = resource.post_bundle(Path("assets/maa_resource")).wait()
    assert job.succeeded

    catalog = load_catalog()
    calibration = load_calibration(Path("config/calibration_1080x2400.yaml"))
    templates = load_templates(Path("assets/templates"))
    recognizer = BoardRecognizer(cal=calibration, templates=templates)
    ctrl = DryRunController()

    reco = BackpackStateRecognition(recognizer=recognizer)
    shop_action = BackpackShopTurnAction(
        recognizer=recognizer,
        catalog=catalog,
        calibration=calibration,
        controller=ctrl,
    )
    menu_action = BackpackMenuAction(calibration=calibration, controller=ctrl)

    assert resource.register_custom_recognition("BackpackStateRecognition", reco)
    assert resource.register_custom_action("BackpackShopTurnAction", shop_action)
    assert resource.register_custom_action("BackpackMenuAction", menu_action)


def test_dry_run_controller_records_drag_and_rotate() -> None:
    ctrl = DryRunController()
    assert ctrl.connect()
    assert ctrl.drag_and_rotate(100, 200, 300, 400, rotation_steps=3, tap_x=850, tap_y=1250)
    assert len(ctrl.gesture_log) == 2
    entry = ctrl.gesture_log[1]
    assert entry["op"] == "drag_and_rotate"
    assert entry["rotation_steps"] == 3
    assert entry["tap_x"] == 850


def test_bot_runner_dry_run_writes_jsonl(tmp_path: Path) -> None:
    catalog = load_catalog()
    calibration = load_calibration(Path("config/calibration_1080x2400.yaml"))
    templates = load_templates(Path("assets/templates"))
    recognizer = BoardRecognizer(cal=calibration, templates=templates)
    runner = BotRunner(
        catalog=catalog,
        calibration=calibration,
        recognizer=recognizer,
        runs_dir=tmp_path,
    )
    report = runner.run_dry(max_matches=1, max_turns=2)
    assert report.mode == "dry_run"
    assert report.turns_executed == 2
    assert report.log_path.exists()
    lines = report.log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    parsed = json.loads(lines[0])
    assert parsed["mode"] == "dry_run"


def test_cli_commands_via_runner(tmp_path: Path) -> None:
    cli_runner = CliRunner()

    res_demo = cli_runner.invoke(app, ["solve-demo", "--time-limit", "1.0"])
    assert res_demo.exit_code == 0
    assert "Status:" in res_demo.stdout
    assert "Star hits:" in res_demo.stdout

    cal_out = tmp_path / "cal.png"
    res_cal = cli_runner.invoke(app, ["calibrate", "--out", str(cal_out)])
    assert res_cal.exit_code == 0
    assert cal_out.exists()

    res_run = cli_runner.invoke(app, ["run", "--dry-run", "--max-turns", "1"])
    assert res_run.exit_code == 0
    assert "Run complete (dry_run):" in res_run.stdout
