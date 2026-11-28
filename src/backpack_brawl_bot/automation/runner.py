"""BotRunner orchestrating dry-run and live MaaFramework execution."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backpack_brawl_bot.automation.actions import (
    BackpackShopTurnAction,
    _recognize_game_state,
)
from backpack_brawl_bot.automation.controller import DryRunController, MaaAdbController
from backpack_brawl_bot.automation.maa_pipeline import build_tasker
from backpack_brawl_bot.models import Catalog, ScreenState
from backpack_brawl_bot.vision import BoardRecognizer, CalibrationConfig


@dataclass
class RunReport:
    """Summary of a completed BotRunner session."""

    mode: str
    log_path: Path
    turns_executed: int
    matches_completed: int
    gestures_count: int


class BotRunner:
    """Orchestrates dry-run simulation or live MaaFramework ranked-mode runs."""

    def __init__(
        self,
        catalog: Catalog,
        calibration: CalibrationConfig,
        recognizer: BoardRecognizer,
        runs_dir: Path = Path("runs"),
        resource_dir: Path = Path("assets/maa_resource"),
    ) -> None:
        self._catalog = catalog
        self._calibration = calibration
        self._recognizer = recognizer
        self._runs_dir = runs_dir
        self._resource_dir = resource_dir

    def _new_log_path(self) -> Path:
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S_%f")
        return self._runs_dir / f"run_{stamp}.jsonl"

    @staticmethod
    def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run_dry(
        self,
        controller: DryRunController | None = None,
        max_matches: int = 1,
        max_turns: int = 20,
    ) -> RunReport:
        """Run the bot loop against a DryRunController and write JSONL telemetry."""
        ctrl = controller or DryRunController()
        ctrl.connect()
        log_path = self._new_log_path()
        shop_action = BackpackShopTurnAction(
            recognizer=self._recognizer,
            catalog=self._catalog,
            calibration=self._calibration,
            controller=ctrl,
        )

        turns = 0
        matches = 0
        for turn_idx in range(max_turns):
            frame = ctrl.screencap()
            state = _recognize_game_state(self._recognizer, frame)
            if state.screen == ScreenState.MATCH_END:
                matches += 1
                self._append_jsonl(
                    log_path,
                    {
                        "turn": turn_idx + 1,
                        "screen": state.screen.value,
                        "event": "match_end",
                        "matches_completed": matches,
                    },
                )
                if matches >= max_matches:
                    break
                continue

            summary = shop_action.execute_turn(state)
            turns += 1
            self._append_jsonl(
                log_path,
                {
                    "turn": turn_idx + 1,
                    "mode": "dry_run",
                    **summary,
                },
            )

        return RunReport(
            mode="dry_run",
            log_path=log_path,
            turns_executed=turns,
            matches_completed=matches,
            gestures_count=len(ctrl.gesture_log),
        )

    def run_live(
        self,
        device_address: str = "emulator-5554",
        max_matches: int = 1,
        max_turns: int = 20,
    ) -> RunReport:
        """Run the bot loop against a live ADB device via MaaFramework Tasker."""
        ctrl = MaaAdbController(address=device_address)
        if not ctrl.connect():
            raise RuntimeError(f"Failed to connect to ADB device {device_address}")

        bundle = build_tasker(
            resource_dir=self._resource_dir,
            controller=ctrl,
            recognizer=self._recognizer,
            catalog=self._catalog,
            calibration=self._calibration,
        )
        log_path = self._new_log_path()
        self._append_jsonl(
            log_path,
            {
                "event": "live_start",
                "device": device_address,
                "max_matches": max_matches,
                "max_turns": max_turns,
            },
        )

        task_job = bundle.tasker.post_task("RankedEntry")
        try:
            task_job.wait()
        except KeyboardInterrupt:
            bundle.tasker.post_stop().wait()
        finally:
            self._append_jsonl(
                log_path,
                {
                    "event": "live_stop",
                    "succeeded": bool(task_job.succeeded),
                },
            )

        return RunReport(
            mode="live",
            log_path=log_path,
            turns_executed=0,
            matches_completed=0,
            gestures_count=0,
        )
