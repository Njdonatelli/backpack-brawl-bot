"""Tests for single-source SemVer versioning across package, CLI, and reassessment logs."""

from __future__ import annotations

import json
import re
from pathlib import Path

from typer.testing import CliRunner

from backpack_brawl_bot import __version__
from backpack_brawl_bot.automation.reassessment import build_reassessment_report
from backpack_brawl_bot.cli import app

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")


def test_package_version_is_valid_semver_and_dynamic_in_pyproject() -> None:
    assert _SEMVER_RE.match(__version__), f"Invalid SemVer: {__version__!r}"
    assert __version__ != "0.1.0"

    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["version"]' in pyproject
    assert "[tool.hatch.version]" in pyproject
    assert 'path = "src/backpack_brawl_bot/__init__.py"' in pyproject


def test_cli_version_command_and_flag() -> None:
    runner = CliRunner()
    res_cmd = runner.invoke(app, ["version"])
    assert res_cmd.exit_code == 0
    assert res_cmd.stdout.strip() == __version__

    res_flag = runner.invoke(app, ["--version"])
    assert res_flag.exit_code == 0
    assert __version__ in res_flag.stdout


def test_reassessment_report_reads_bot_version_from_jsonl(tmp_path: Path) -> None:
    log_path = tmp_path / "run_ver.jsonl"
    log_path.write_text(
        json.dumps({"event": "live_start", "bot_version": "0.9.1", "hero": "ronan"}) + "\n",
        encoding="utf-8",
    )
    report = build_reassessment_report(log_path, stop_reason="test")
    assert report.bot_version == "0.9.1"
    assert "version=0.9.1" in report.format_summary()
