"""Bounded device and emulator health recovery seam for unattended live runs."""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from backpack_brawl_bot.automation.controller import DeviceController, DryRunController

DEFAULT_APP_INTENT = "com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity"
DEFAULT_ADB_TASK_NAME = "BBB ADB Server"
DEFAULT_EMULATOR_SCRIPT = (
    Path(__file__).resolve().parents[3] / "scripts" / "start_emulator.ps1"
)


@dataclass(frozen=True)
class RecoveryResult:
    """Outcome of a single bounded device recovery attempt."""

    recovered: bool
    action: str
    detail: str
    attempts_in_window: int


@runtime_checkable
class DeviceHealthAdapter(Protocol):
    """Protocol for bounded ADB/emulator recovery adapters used by BotRunner."""

    def attempt_recovery(
        self,
        ctrl: DeviceController,
        *,
        serial: str = "emulator-5554",
        poll_delay_s: float | None = None,
    ) -> RecoveryResult:
        """Attempt bounded device recovery and return a structured result."""
        ...


def _default_run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a recovery subprocess safely without raising or flashing console windows."""
    timeout_s = 180.0 if "-WaitForBoot" in cmd else 30.0
    creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            creationflags=creationflags,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=1,
            stdout="",
            stderr=str(exc),
        )


class DeviceSupervisor:
    """Bounded two-step ADB/emulator supervisor enforcing a rolling hourly cap.

    Recovery sequence (never runs on ``DryRunController``):
    1. Restart the ``BBB ADB Server`` Windows Scheduled Task and try ``ctrl.connect()``.
    2. If Step 1 fails, invoke ``scripts/start_emulator.ps1 -Restart -WaitForBoot``
       (preserving ``-gpu swiftshader_indirect -memory 3072 -no-snapshot``), then
       reconnect ``ctrl.connect()`` and relaunch the Backpack Brawl activity intent.

    All attempts are tracked in a rolling ``window_s`` window (default 3600s) and
    capped at ``max_recoveries_per_hour`` (default 2) to prevent silent restart loops.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        run_cmd: Callable[[list[str]], Any] | None = None,
        reconnect_fn: Callable[[DeviceController], bool] | None = None,
        max_recoveries_per_hour: int = 2,
        window_s: float = 3600.0,
        adb_task_name: str = DEFAULT_ADB_TASK_NAME,
        emulator_script: Path = DEFAULT_EMULATOR_SCRIPT,
        app_intent: str = DEFAULT_APP_INTENT,
    ) -> None:
        if max_recoveries_per_hour < 0:
            raise ValueError("max_recoveries_per_hour must be >= 0")
        if window_s <= 0:
            raise ValueError("window_s must be > 0")
        self._clock = clock
        self._run_cmd: Callable[[list[str]], Any] = run_cmd or _default_run_cmd
        self._reconnect_fn = reconnect_fn
        self._max_recoveries_per_hour = int(max_recoveries_per_hour)
        self._window_s = float(window_s)
        self._adb_task_name = adb_task_name
        self._emulator_script = Path(emulator_script)
        self._app_intent = app_intent
        self._attempt_timestamps: list[float] = []

    def _prune_window(self, now: float) -> None:
        """Drop attempt timestamps outside the rolling recovery window."""
        self._attempt_timestamps = [
            ts for ts in self._attempt_timestamps if (now - ts) < self._window_s
        ]

    def attempts_in_window(self) -> int:
        """Return the number of recovery attempts recorded in the current rolling window."""
        now = float(self._clock())
        self._prune_window(now)
        return len(self._attempt_timestamps)

    def remaining_budget(self) -> int:
        """Return remaining recovery attempts available in the current rolling window."""
        return max(0, self._max_recoveries_per_hour - self.attempts_in_window())

    def _build_adb_restart_cmd(self) -> list[str]:
        escaped = self._adb_task_name.replace("'", "''")
        ps_script = (
            f"Stop-ScheduledTask -TaskName '{escaped}' -ErrorAction SilentlyContinue; "
            "Start-Sleep -Milliseconds 500; "
            f"Start-ScheduledTask -TaskName '{escaped}'"
        )
        return [
            "powershell",
            "-NoProfile",
            "-WindowStyle",
            "Hidden",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            ps_script,
        ]

    def _build_emulator_restart_cmd(self, serial: str) -> list[str]:
        # Intentionally omit -GpuMode so start_emulator.ps1 preserves
        # -gpu swiftshader_indirect -memory 3072 -no-snapshot.
        cmd = [
            "powershell",
            "-NoProfile",
            "-WindowStyle",
            "Hidden",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(self._emulator_script),
            "-Restart",
            "-WaitForBoot",
        ]
        match = re.fullmatch(r"emulator-(\d+)", serial.strip())
        if match and match.group(1) != "5554":
            cmd.extend(["-Port", match.group(1)])
        return cmd

    def _exec(self, cmd: list[str]) -> tuple[int, str]:
        try:
            res = self._run_cmd(cmd)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            return 1, str(exc)

        if isinstance(res, bool):
            return (0 if res else 1), ""
        if isinstance(res, int):
            return res, ""
        returncode = int(getattr(res, "returncode", 1))
        stderr = str(getattr(res, "stderr", "") or "").strip()
        stdout = str(getattr(res, "stdout", "") or "").strip()
        output = stderr or stdout
        return returncode, output

    def _try_reconnect(self, ctrl: DeviceController) -> tuple[bool, str]:
        try:
            ok = (
                bool(self._reconnect_fn(ctrl))
                if self._reconnect_fn is not None
                else bool(ctrl.connect())
            )
            return ok, ""
        except (RuntimeError, OSError) as exc:
            return False, str(exc)

    def _try_start_app(self, ctrl: DeviceController) -> tuple[bool, str]:
        try:
            return bool(ctrl.start_app(self._app_intent)), ""
        except (RuntimeError, OSError) as exc:
            return False, str(exc)

    def attempt_recovery(
        self,
        ctrl: DeviceController,
        *,
        serial: str = "emulator-5554",
        poll_delay_s: float | None = None,
    ) -> RecoveryResult:
        """Attempt bounded ADB restart then emulator cold boot within rolling hourly cap."""
        if isinstance(ctrl, DryRunController):
            return RecoveryResult(
                recovered=False,
                action="skipped_dry_run",
                detail="Recovery disabled for DryRunController.",
                attempts_in_window=self.attempts_in_window(),
            )
        if poll_delay_s is not None and poll_delay_s <= 0:
            return RecoveryResult(
                recovered=False,
                action="skipped_zero_poll_delay",
                detail="Recovery disabled when poll_delay_s == 0.",
                attempts_in_window=self.attempts_in_window(),
            )

        now = float(self._clock())
        self._prune_window(now)
        if len(self._attempt_timestamps) >= self._max_recoveries_per_hour:
            return RecoveryResult(
                recovered=False,
                action="budget_exhausted",
                detail=(
                    f"Rolling recovery budget exhausted "
                    f"({len(self._attempt_timestamps)}/{self._max_recoveries_per_hour} "
                    f"in last {int(self._window_s)}s)."
                ),
                attempts_in_window=len(self._attempt_timestamps),
            )

        self._attempt_timestamps.append(now)
        attempts = len(self._attempt_timestamps)

        # Step 1: Lightweight ADB scheduled-task restart + reconnect.
        adb_rc, _adb_out = self._exec(self._build_adb_restart_cmd())
        ok_step1, err_step1 = self._try_reconnect(ctrl)
        if ok_step1:
            return RecoveryResult(
                recovered=True,
                action="adb_restart",
                detail=(
                    f"Restarted '{self._adb_task_name}' (rc={adb_rc}) "
                    f"and reconnected to {serial}."
                ),
                attempts_in_window=attempts,
            )

        # Step 2: Cold-restart emulator via scripts/start_emulator.ps1 + reconnect + relaunch.
        emu_rc, emu_out = self._exec(self._build_emulator_restart_cmd(serial))
        if emu_rc != 0:
            step1_note = err_step1 or f"adb_rc={adb_rc}"
            emu_note = f": {emu_out}" if emu_out else ""
            return RecoveryResult(
                recovered=False,
                action="emulator_restart_failed",
                detail=(
                    f"ADB reconnect failed ({step1_note}); "
                    f"emulator cold restart failed (rc={emu_rc}{emu_note})."
                ),
                attempts_in_window=attempts,
            )

        ok_step2, err_step2 = self._try_reconnect(ctrl)
        if not ok_step2:
            err_note = f": {err_step2}" if err_step2 else "."
            return RecoveryResult(
                recovered=False,
                action="emulator_reconnect_failed",
                detail=f"Cold-restarted {serial} but reconnect failed{err_note}",
                attempts_in_window=attempts,
            )

        ok_app, err_app = self._try_start_app(ctrl)
        if not ok_app:
            err_note = f": {err_app}" if err_app else "."
            return RecoveryResult(
                recovered=False,
                action="app_relaunch_failed",
                detail=f"Reconnected to {serial} after cold restart but app relaunch failed{err_note}",
                attempts_in_window=attempts,
            )

        return RecoveryResult(
            recovered=True,
            action="emulator_cold_restart",
            detail=(
                f"Cold-restarted {serial} via {self._emulator_script.name}, "
                "reconnected, and relaunched Backpack Brawl."
            ),
            attempts_in_window=attempts,
        )
