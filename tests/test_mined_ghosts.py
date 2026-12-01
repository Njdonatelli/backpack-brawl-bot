"""Tests for live-run miner and calibrated ghost profiles."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from backpack_brawl_bot.models import load_full_catalog, load_heroes
from backpack_brawl_bot.sim.ghosts import (
    generate_ghost_board,
    get_rank_profile,
    load_calibrated_profiles,
)

_MINER_PATH = Path(__file__).resolve().parents[1] / "scripts" / "mine_live_runs.py"
_SPEC = importlib.util.spec_from_file_location("mine_live_runs", _MINER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
mine_runs = _MOD.mine_runs


def test_mined_ghosts_json_structure() -> None:
    data_path = Path(__file__).resolve().parents[1] / "data" / "mined_ghosts.json"
    assert data_path.exists()
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    for key in ("summary", "previews", "diagnostics", "opponent_curves", "calibrated_profiles"):
        assert key in payload
    assert payload["summary"]["completed_runs_mined"] > 0
    assert "heroic" in payload["calibrated_profiles"]


def test_mine_runs_skips_bad_lines(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    log_file = runs_dir / "run_20261130_000001_000001.jsonl"
    log_file.write_text(
        '{"event": "live_start", "hero": "ronan"}\n'
        '{"screen": "SHOP", "round_num": 1, "gold": 4, "buys": 0, "rerolls": 2, "cpstat": {"placed_count": 2, "occupied_cells": 3, "unlocked_cells": 22, "estimated_dps": 2.5}}\n'
        "{broken_json_line\n",
        encoding="utf-8",
    )
    report = mine_runs(runs_dir=runs_dir, previews_dir=tmp_path / "missing", min_age_seconds=0.0)
    assert report["summary"]["completed_runs_mined"] == 1
    assert report["summary"]["skipped_lines"] == 1
    assert report["diagnostics"]["shop_droughts_count"] == 1


def test_load_calibrated_profiles_and_generate_ghost() -> None:
    data_path = Path(__file__).resolve().parents[1] / "data" / "mined_ghosts.json"
    profiles = load_calibrated_profiles(data_path)
    assert "heroic" in profiles
    heroic = get_rank_profile("heroic", calibrated_path=data_path)
    assert heroic.name == "heroic"

    catalog = load_full_catalog()
    heroes = load_heroes()
    ghost = generate_ghost_board(
        round_num=5,
        rank="heroic",
        catalog=catalog,
        heroes=heroes,
        seed=42,
    )
    assert ghost.rank == "heroic"
    assert ghost.item_count >= 2
