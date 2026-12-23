"""Unit and regression tests for Season 8 (8.1.1) calibration isolation, meta bounds, and hygiene."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

from backpack_brawl_bot.automation.controller import DeviceController, DryRunController
from backpack_brawl_bot.automation.runner import BotRunner
from backpack_brawl_bot.models import Catalog, ScreenState, load_full_catalog
from backpack_brawl_bot.models.guide_rules import DEFAULT_LIVE_FEEDBACK_PATH
from backpack_brawl_bot.sim.telemetry import (
    SEASON_8_MIN_RUN_DATE,
    calibrate_all_heroes_from_live_runs,
    discover_heroes_from_runs,
)
from backpack_brawl_bot.solver.board_ev import EvWeights
from backpack_brawl_bot.solver.ev_calibration import (
    DEFAULT_EV_WEIGHTS_PATH,
    EvCalibrationReport,
    calibrate_ev_weights_from_ghosts,
    extract_combat_cohorts_from_runs,
    save_calibrated_ev_weights,
)
from backpack_brawl_bot.vision import BoardRecognizer, OcrBox, TemplateLibrary, load_calibration
from backpack_brawl_bot.vision.tooltip import load_tooltip_cache

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MINER_PATH = _REPO_ROOT / "scripts" / "mine_live_runs.py"
_MINER_SPEC = importlib.util.spec_from_file_location("mine_live_runs_s8", _MINER_PATH)
assert _MINER_SPEC is not None and _MINER_SPEC.loader is not None
_MINER_MOD = importlib.util.module_from_spec(_MINER_SPEC)
_MINER_SPEC.loader.exec_module(_MINER_MOD)
mine_runs = _MINER_MOD.mine_runs


class _FakeNonDryController(DeviceController):
    """Minimal non-DryRunController test double to verify runner temp-dir output_path isolation."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self._idx = 0
        self.clicks: list[tuple[int, int]] = []

    def connect(self) -> bool:
        return True

    def screencap(self) -> np.ndarray:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame

    def click(self, x: int, y: int) -> None:
        self.clicks.append((x, y))

    def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 250) -> None:
        del x1, y1, x2, y2, duration_ms

    def resolution(self) -> tuple[int, int]:
        h, w = self._frames[0].shape[:2]
        return (w, h)


def _run_temp_match_end(
    tmp_path: Path,
    controller: DeviceController,
) -> None:
    cal = load_calibration()
    catalog = load_full_catalog()

    class _MatchEndOcr:
        def detect_boxes(self, image: np.ndarray) -> list[OcrBox]:
            del image
            return [
                OcrBox(text="Victory!", score=0.99, x=260, y=340, w=200, h=60),
                OcrBox(text="Finish", score=0.99, x=430, y=1320, w=160, h=60),
            ]

        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return ""

    class _MatchEndRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(
                cal=cal,
                templates=TemplateLibrary(),
                catalog=catalog,
                ocr_fn=_MatchEndOcr(),
            )

        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.MATCH_END, 0.99

    runner = BotRunner(
        catalog=catalog,
        calibration=cal,
        recognizer=_MatchEndRec(),
        runs_dir=tmp_path,
    )
    rep = runner.run_live(
        controller=controller,
        max_matches=1,
        max_turns=2,
        max_idle_polls=3,
        poll_delay_s=0.001,
        hero="ronan",
        collect_rewards=False,
        daily_revenue=False,
        audit_every_matches=0,
    )
    assert rep.matches_completed == 1


def test_runner_temp_dir_never_mutates_repo_live_calibration_feedback(tmp_path: Path) -> None:
    """Neither DryRunController nor temp-dir live runs may overwrite repo data/live_calibration_feedback.json."""
    assert DEFAULT_LIVE_FEEDBACK_PATH.is_file()
    before_bytes = DEFAULT_LIVE_FEEDBACK_PATH.read_bytes()
    before_sha = hashlib.sha256(before_bytes).hexdigest()
    before_mtime_ns = DEFAULT_LIVE_FEEDBACK_PATH.stat().st_mtime_ns

    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    # 1. DryRunController with temp runs_dir
    dry_dir = tmp_path / "dry_runs"
    dry_dir.mkdir()
    _run_temp_match_end(dry_dir, DryRunController(frames=[frame] * 4, resolution=(720, 1600)))

    # 2. Non-DryRunController with temp runs_dir (must write isolated feedback inside temp_dir only)
    mock_dir = tmp_path / "mock_runs"
    mock_dir.mkdir()
    _run_temp_match_end(mock_dir, _FakeNonDryController(frames=[frame] * 4))

    after_bytes = DEFAULT_LIVE_FEEDBACK_PATH.read_bytes()
    assert hashlib.sha256(after_bytes).hexdigest() == before_sha
    assert DEFAULT_LIVE_FEEDBACK_PATH.stat().st_mtime_ns == before_mtime_ns
    assert (mock_dir / "live_calibration_feedback.json").is_file()
    assert not (dry_dir / "live_calibration_feedback.json").is_file()


def test_season8_filter_excludes_pre_20261219_runs_and_protects_core_items(tmp_path: Path) -> None:
    """Season 8 date boundary drops pre-2026-12-19 logs; protected items never get negative deltas."""
    # Pre-Season-8 log (2026-12-10) — must be excluded when min_run_date=SEASON_8_MIN_RUN_DATE.
    old_log = tmp_path / "run_20261210_120000_000001.jsonl"
    old_rows = [
        {"event": "live_start", "hero": "ronan", "bot_version": "0.9.45"},
        {"screen": "SHOP", "round_num": 1, "occupied_cells": 10, "unlocked_cells": 20, "buys": 1, "gold": 1, "bought_names": ["Broom"]},
        {"screen": "UNKNOWN", "ocr_texts": ["Defeat!"]},
    ]
    old_log.write_text("\n".join(json.dumps(r) for r in old_rows) + "\n", encoding="utf-8")

    # Season 8 log (2026-12-20) with hero="random" -> random_hero_detected -> skara.
    s8_log = tmp_path / "run_20261220_120000_000001.jsonl"
    s8_rows: list[dict[str, Any]] = [
        {"event": "live_start", "hero": "random", "bot_version": "0.9.45"},
        {"event": "random_hero_detected", "match_idx": 1, "rolled_hero": "skara"},
    ]
    # 4 losses with Mythic Rune of R'lyeh + Skara Bandage + common Broom on round 2,
    # plus 4 wins with Wooden Sword on round 2 (so baseline WR(r=2)=0.5 and the losing items have -0.5 lift).
    for _ in range(4):
        s8_rows.extend([
            {"screen": "SHOP", "round_num": 2, "occupied_cells": 12, "unlocked_cells": 20, "buys": 1, "gold": 1, "bought_names": ["Rune of R'lyeh", "Bandage", "Broom"]},
            {"screen": "UNKNOWN", "ocr_texts": ["Defeat!"]},
            {"event": "match_summary", "outcome": "LOSS"},
        ])
    for _ in range(4):
        s8_rows.extend([
            {"screen": "SHOP", "round_num": 2, "occupied_cells": 12, "unlocked_cells": 20, "buys": 1, "gold": 1, "bought_names": ["Wooden Sword"]},
            {"screen": "UNKNOWN", "ocr_texts": ["Victory!"]},
            {"event": "match_summary", "outcome": "WIN"},
        ])
    # Bogus OCR round 144 must be clamped into 1..25.
    s8_rows.extend([
        {"screen": "SHOP", "round_num": 144, "occupied_cells": 12, "unlocked_cells": 20, "buys": 0, "gold": 1, "bought_names": []},
        {"screen": "UNKNOWN", "ocr_texts": ["Victory!"]},
    ])
    s8_log.write_text("\n".join(json.dumps(r) for r in s8_rows) + "\n", encoding="utf-8")

    heroes = discover_heroes_from_runs(
        tmp_path, min_bytes=10, min_bot_version="0.9.19", min_run_date=SEASON_8_MIN_RUN_DATE
    )
    assert heroes == ["skara"]

    fb_all = calibrate_all_heroes_from_live_runs(
        runs_dir=tmp_path,
        output_path=None,
        min_item_samples=4,
        min_samples=8,
        include_active=True,
        min_bot_version="0.9.19",
        min_run_date=SEASON_8_MIN_RUN_DATE,
    )
    assert fb_all["season"] == "8.1.1"
    assert fb_all["runs_analyzed"] == 1  # Pre-Season-8 log excluded!
    assert "random" not in fb_all["by_hero"]
    assert "skara" in fb_all["by_hero"]
    assert all(1 <= int(r) <= 25 for r in fb_all["round_baseline_win_rates"])
    # Mythic Rune of R'lyeh and unscoped global hero-exclusive Bandage must NOT receive negative penalties.
    assert fb_all["item_score_deltas"].get("rune_of_r_lyeh", 0.0) >= 0.0
    assert fb_all["item_score_deltas"].get("bandage", 0.0) >= 0.0
    assert fb_all["by_hero"]["skara"]["item_score_deltas"].get("rune_of_r_lyeh", 0.0) >= 0.0
    # Unprotected Shared losing item (Broom) still receives negative delta.
    assert fb_all["item_score_deltas"].get("broom", 0.0) < 0.0

    # min_samples gate excludes heroes below threshold.
    fb_strict = calibrate_all_heroes_from_live_runs(
        runs_dir=tmp_path,
        output_path=None,
        min_item_samples=4,
        min_samples=50,
        include_active=True,
        min_bot_version="0.9.19",
        min_run_date=SEASON_8_MIN_RUN_DATE,
    )
    assert fb_strict["by_hero"] == {}


def test_mine_runs_clamps_rounds_to_1_25_and_filters_season8(tmp_path: Path) -> None:
    """mine_runs excludes pre-2026-12-19 logs when filtered and drops rounds outside 1..25."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    (runs_dir / "run_20261215_000001_000001.jsonl").write_text(
        '{"event": "live_start", "hero": "ronan"}\n'
        '{"screen": "SHOP", "round_num": 3, "cpstat": {"placed_count": 3, "occupied_cells": 6, "unlocked_cells": 16, "estimated_dps": 4.0}}\n',
        encoding="utf-8",
    )
    (runs_dir / "run_20261220_000001_000001.jsonl").write_text(
        '{"event": "live_start", "hero": "random"}\n'
        '{"event": "random_hero_detected", "rolled_hero": "pepper"}\n'
        '{"screen": "SHOP", "round_num": 5, "cpstat": {"placed_count": 5, "occupied_cells": 12, "unlocked_cells": 22, "estimated_dps": 8.0}}\n'
        '{"screen": "SHOP", "round_num": 105, "cpstat": {"placed_count": 4, "occupied_cells": 10, "unlocked_cells": 10, "estimated_dps": 5.0}}\n'
        '{"screen": "SHOP", "round_num": 251, "cpstat": {"placed_count": 0, "occupied_cells": 11, "unlocked_cells": 16, "estimated_dps": 0.0}}\n'
        '{"screen": "SHOP", "round_num": 26, "cpstat": {"placed_count": 8, "occupied_cells": 20, "unlocked_cells": 30, "estimated_dps": 12.0}}\n',
        encoding="utf-8",
    )

    rep = mine_runs(
        runs_dir=runs_dir,
        previews_dir=tmp_path / "missing",
        min_age_seconds=0.0,
        min_run_date=SEASON_8_MIN_RUN_DATE,
    )
    assert rep["summary"]["completed_runs_mined"] == 1
    assert rep["summary"]["heroes_seen"] == {"pepper": 1}
    by_round = rep["opponent_curves"]["by_round"]
    assert list(by_round.keys()) == ["5"]
    assert all(1 <= int(k) <= 25 for k in by_round)


def test_ev_calibration_rejects_negative_ev_separation_and_filters_season8(tmp_path: Path) -> None:
    """Negative ev_separation cohorts are rejected in both calibration and save_calibrated_ev_weights."""
    catalog: Catalog = load_full_catalog()

    # Pre-Season-8 log must be ignored when min_run_date=SEASON_8_MIN_RUN_DATE.
    (tmp_path / "run_20261210_000001_000001.jsonl").write_text(
        '{"event": "live_start", "hero": "enoch"}\n'
        '{"screen": "SHOP", "round_num": 2, "unlocked_cells": 16, "board_items": ["rock"]}\n'
        '{"event": "battle_log_assessment", "round_num": 2, "outcome": "WIN"}\n',
        encoding="utf-8",
    )
    wins_old, losses_old = extract_combat_cohorts_from_runs(
        tmp_path, catalog, hero="enoch", min_run_date=SEASON_8_MIN_RUN_DATE
    )
    assert wins_old == [] and losses_old == []

    # Inverted Season 8 cohort: early tiny WINs vs late huge LOSSes -> negative EV separation!
    inv_rows = [
        {"event": "live_start", "hero": "random"},
        {"event": "random_hero_detected", "rolled_hero": "enoch"},
        {"screen": "SHOP", "round_num": 1, "unlocked_cells": 14, "board_items": ["rock"]},
        {"event": "battle_log_assessment", "round_num": 1, "outcome": "WIN"},
        {"screen": "SHOP", "round_num": 2, "unlocked_cells": 14, "board_items": ["rock"]},
        {"event": "battle_log_assessment", "round_num": 2, "outcome": "WIN"},
        {"screen": "SHOP", "round_num": 12, "unlocked_cells": 40, "board_items": ["soulharvester", "cat_o_lantern", "jack_o_lantern", "ancient_soul", "black_cat"]},
        {"event": "battle_log_assessment", "round_num": 12, "outcome": "LOSS"},
        {"screen": "SHOP", "round_num": 13, "unlocked_cells": 42, "board_items": ["grim_scythe", "cat_o_lantern", "jack_o_lantern", "ancient_soul", "black_cat"]},
        {"event": "battle_log_assessment", "round_num": 13, "outcome": "LOSS"},
    ]
    (tmp_path / "run_20261220_000001_000001.jsonl").write_text(
        "\n".join(json.dumps(r) for r in inv_rows) + "\n", encoding="utf-8"
    )

    rep = calibrate_ev_weights_from_ghosts(
        catalog,
        ghosts_path=tmp_path / "missing.json",
        hero="enoch",
        runs_dir=tmp_path,
        min_run_date=SEASON_8_MIN_RUN_DATE,
    )
    assert rep.ev_separation > 0.0
    assert any("rejected_negative_ev_separation_empirical" in n for n in rep.notes)

    # save_calibrated_ev_weights rejects negative ev_separation & strips stale negative/random disk entries.
    out_path = tmp_path / "ev_weights.json"
    out_path.write_text(
        json.dumps(
            {
                "by_hero": {
                    "random": {"ev_separation": -34.27, "weights": {}},
                    "stale_neg": {"ev_separation": -5.0, "weights": {}},
                }
            }
        ),
        encoding="utf-8",
    )
    bad_rep = EvCalibrationReport(
        hero="ronan",
        ghosts_path="missing",
        recommended_weights=EvWeights(),
        late_sample_count=10,
        early_sample_count=10,
        late_mean_ev=10.0,
        early_mean_ev=25.0,
        ev_separation=-15.0,
        late_star_mean=1.0,
        early_star_mean=2.0,
        late_mechanic_mean=1.0,
        early_mechanic_mean=2.0,
        star_lift_ratio=0.9,
        mechanic_lift_ratio=0.9,
        mechanic_weights={},
        calibrated_synergy_bias=0.8,
        mined_runs_count=1,
        notes=("inverted",),
    )
    save_calibrated_ev_weights({"enoch": rep, "ronan": bad_rep}, out_path)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert "random" not in saved["by_hero"]
    assert "stale_neg" not in saved["by_hero"]
    assert "ronan" not in saved["by_hero"]
    assert "enoch" in saved["by_hero"]
    assert all(v["ev_separation"] >= 0.0 for v in saved["by_hero"].values())


def test_repo_season8_data_artifacts_are_clean_and_valid() -> None:
    """Verify regenerated repo data/*.json artifacts meet all Season 8 invariants."""
    # 1. data/mined_ghosts.json: zero rounds outside 1..25
    ghosts = json.loads((_REPO_ROOT / "data" / "mined_ghosts.json").read_text(encoding="utf-8"))
    by_round = ghosts["opponent_curves"]["by_round"]
    assert len(by_round) > 0
    assert all(1 <= int(k) <= 25 for k in by_round), f"Invalid rounds: {sorted(by_round)}"

    # 2. data/ev_weights_calibrated.json: zero negative ev_separation cohorts & no 'random'
    ev_path = _REPO_ROOT / DEFAULT_EV_WEIGHTS_PATH
    ev_data = json.loads(ev_path.read_text(encoding="utf-8"))
    assert "random" not in ev_data["by_hero"]
    assert len(ev_data["by_hero"]) >= 10
    for hero_key, entry in ev_data["by_hero"].items():
        assert float(entry["ev_separation"]) >= 0.0, f"Negative ev_separation for {hero_key}"

    # 3. data/live_calibration_feedback.json: Season 8 round-normalized, valid rounds, protected items intact
    lcf = json.loads(DEFAULT_LIVE_FEEDBACK_PATH.read_text(encoding="utf-8"))
    assert lcf["round_normalized"] is True
    assert lcf.get("season") == "8.1.1"
    assert lcf.get("min_run_date") == SEASON_8_MIN_RUN_DATE
    assert "random" not in (lcf.get("by_hero") or {})
    assert all(1 <= int(r) <= 25 for r in lcf.get("round_baseline_win_rates", {}))
    assert lcf.get("item_score_deltas", {}).get("rune_of_r_lyeh", 0.0) >= 0.0
    assert lcf.get("item_score_deltas", {}).get("bandage", 0.0) >= 0.0

    # 4. data/tooltip_cache.json: loads cleanly through sanitize_tooltip with no Unique/Relic entries
    cat = load_full_catalog()
    tc_path = _REPO_ROOT / "data" / "tooltip_cache.json"
    raw_tc = json.loads(tc_path.read_text(encoding="utf-8"))
    loaded_tc = load_tooltip_cache(tc_path, catalog=cat)
    assert len(loaded_tc) == len(raw_tc)
    names = {tip.name for tip in loaded_tc.values()}
    assert "Young Squire" not in names
    assert "Cactrio" not in names
    assert all(tip.rarity.lower() not in ("unique", "relic") for tip in loaded_tc.values())
