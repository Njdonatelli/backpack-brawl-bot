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
from backpack_brawl_bot.automation.device_target import is_network_serial

DEFAULT_APP_PACKAGE = "com.rapidfiregames.backpackbrawl"
DEFAULT_APP_INTENT = "com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity"
DEFAULT_ADB_TASK_NAME = "BBB ADB Server"
DEFAULT_EMULATOR_SCRIPT = (
    Path(__file__).resolve().parents[3] / "scripts" / "start_emulator.ps1"
)
_VALID_TASK_NAME_RE = re.compile(r"^[A-Za-z0-9 _.-]{1,80}$")
_VALID_SERIAL_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_EMULATOR_SERIAL_RE = re.compile(r"emulator-\d+")


@dataclass(frozen=True)
class GuestHealthStatus:
    """Snapshot of Android guest OS load, uptime, and memory/swap pressure."""

    healthy: bool
    uptime_s: float
    load_1m: float
    load_5m: float
    mem_available_mb: float
    swap_used_mb: float
    reason: str = ""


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
        force_emulator_restart: bool = False,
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
        if not _VALID_TASK_NAME_RE.fullmatch(str(adb_task_name or "")):
            raise ValueError(f"Invalid adb_task_name: {adb_task_name!r}")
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

    def _recover_physical_device(
        self,
        ctrl: DeviceController,
        serial: str,
        attempts: int,
        err_step1: str,
        *,
        force_app_restart: bool = False,
    ) -> RecoveryResult:
        """Recover a real device: re-run ``adb connect`` for Wi-Fi serials, else give up.

        Wi-Fi serials are ip:port or the mDNS ``adb-<id>._adb-tls-connect._tcp`` name.
        A USB device that ADB cannot reach needs a human (cable, unlock, USB-debug prompt).
        When ``force_app_restart`` is True (e.g. ANR storm #6+), force-stop the wedged app
        before relaunching so ``start_app`` does not just foreground a frozen activity.
        """
        if not is_network_serial(serial) or not _VALID_SERIAL_RE.fullmatch(serial):
            return RecoveryResult(
                recovered=False,
                action="physical_device_unrecoverable",
                detail=(
                    f"ADB reconnect to physical device {serial} failed "
                    f"({err_step1 or 'forced'}); check cable, unlock and USB-debugging prompt."
                ),
                attempts_in_window=attempts,
            )

        rc, out = self._exec(["adb", "connect", serial])
        ok, err = self._try_reconnect(ctrl)
        if rc != 0 or not ok:
            return RecoveryResult(
                recovered=False,
                action="network_reconnect_failed",
                detail=f"adb connect {serial} failed (rc={rc}): {err or out}".strip(),
                attempts_in_window=attempts,
            )

        force_stopped = False
        if force_app_restart:
            ok_stop, _err_stop = self._try_stop_app(ctrl)
            if not ok_stop:
                pkg = self._app_intent.split("/")[0].strip()
                stop_rc, _stop_out = self._exec(["adb", "-s", serial, "shell", "am", "force-stop", pkg])
                ok_stop = stop_rc == 0
            force_stopped = ok_stop

        ok_app, err_app = self._try_start_app(ctrl)
        if not ok_app:
            return RecoveryResult(
                recovered=False,
                action="app_relaunch_failed",
                detail=f"Reconnected to {serial} but app relaunch failed: {err_app}",
                attempts_in_window=attempts,
            )
        if force_app_restart:
            relaunch_note = (
                "force-stopped and relaunched Backpack Brawl."
                if force_stopped
                else "attempted force-stop (failed) and relaunched Backpack Brawl."
            )
        else:
            relaunch_note = "and relaunched Backpack Brawl."
        return RecoveryResult(
            recovered=True,
            action="network_reconnect",
            detail=f"Re-ran adb connect {serial}, reconnected, {relaunch_note}",
            attempts_in_window=attempts,
        )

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

    def _try_stop_app(self, ctrl: DeviceController) -> tuple[bool, str]:
        stop_fn = getattr(ctrl, "stop_app", None)
        if not callable(stop_fn):
            return False, "controller has no stop_app"
        pkg = self._app_intent.split("/")[0].strip()
        try:
            return bool(stop_fn(pkg)), ""
        except (RuntimeError, OSError) as exc:
            return False, str(exc)

    def _try_start_app(self, ctrl: DeviceController) -> tuple[bool, str]:
        try:
            return bool(ctrl.start_app(self._app_intent)), ""
        except (RuntimeError, OSError) as exc:
            return False, str(exc)

    def check_guest_health(
        self,
        serial: str = "emulator-5554",
        *,
        min_uptime_s: float = 420.0,
        max_load_5m: float = 12.0,
        max_swap_used_mb: float = 1600.0,
        min_mem_available_mb: float = 350.0,
    ) -> GuestHealthStatus:
        """Inspect Android guest uptime, 5m loadavg, and swap pressure via ADB.

        Ignores the initial boot burst (`uptime_s < min_uptime_s`) so fresh cold boots
        never false-trigger a restart, while catching sustained SwiftShader/system_server
        thrashing (`load_5m >= 12.0`) or heavy swap exhaustion (`swap_used_mb >= 1600`).
        """
        clean_serial = str(serial or "").strip()
        if not _VALID_SERIAL_RE.fullmatch(clean_serial):
            raise ValueError(f"Invalid ADB serial: {serial!r}")
        # Thresholds are tuned for a 3 GB SwiftShader emulator. Real phones/tablets run
        # GBs of zram swap (Samsung RAM Plus) by design, so they would false-trigger a relaunch.
        if not _EMULATOR_SERIAL_RE.fullmatch(clean_serial):
            return GuestHealthStatus(
                healthy=True,
                uptime_s=0.0,
                load_1m=0.0,
                load_5m=0.0,
                mem_available_mb=0.0,
                swap_used_mb=0.0,
                reason="physical_device_skipped",
            )
        shell_cmd = (
            "cat /proc/uptime; echo ---; cat /proc/loadavg; echo ---; "
            "grep -E 'MemAvailable|SwapTotal|SwapFree' /proc/meminfo"
        )
        cmd = ["adb", "-s", clean_serial, "shell", shell_cmd]
        rc, out = self._exec(cmd)
        if rc != 0 or not out:
            low_out = (out or "").lower()
            if "timed out" in low_out or "timeout" in low_out:
                return GuestHealthStatus(
                    healthy=False,
                    uptime_s=0.0,
                    load_1m=0.0,
                    load_5m=0.0,
                    mem_available_mb=0.0,
                    swap_used_mb=0.0,
                    reason="adb_probe_timeout",
                )
            return GuestHealthStatus(
                healthy=True,
                uptime_s=0.0,
                load_1m=0.0,
                load_5m=0.0,
                mem_available_mb=0.0,
                swap_used_mb=0.0,
                reason="probe_unavailable",
            )
        sections = [s.strip() for s in out.split("---")]
        uptime_s = 0.0
        load_1m = 0.0
        load_5m = 0.0
        mem_avail_kb = 0.0
        swap_total_kb = 0.0
        swap_free_kb = 0.0
        if sections:
            toks = sections[0].split()
            if toks:
                try:
                    uptime_s = float(toks[0])
                except ValueError:
                    uptime_s = 0.0
        if len(sections) >= 2:
            ltoks = sections[1].split()
            if len(ltoks) >= 2:
                try:
                    load_1m = float(ltoks[0])
                    load_5m = float(ltoks[1])
                except ValueError:
                    load_1m = load_5m = 0.0
        if len(sections) >= 3:
            for line in sections[2].splitlines():
                m = re.match(r"^(MemAvailable|SwapTotal|SwapFree):\s+(\d+)", line.strip())
                if not m:
                    continue
                key, val_kb = m.group(1), float(m.group(2))
                if key == "MemAvailable":
                    mem_avail_kb = val_kb
                elif key == "SwapTotal":
                    swap_total_kb = val_kb
                elif key == "SwapFree":
                    swap_free_kb = val_kb
        mem_available_mb = round(mem_avail_kb / 1024.0, 1)
        swap_used_mb = round(max(0.0, swap_total_kb - swap_free_kb) / 1024.0, 1)

        reasons: list[str] = []
        if uptime_s >= min_uptime_s:
            if load_5m >= max_load_5m:
                reasons.append(f"load_5m={load_5m:.1f}>={max_load_5m:.1f}")
            if swap_used_mb >= max_swap_used_mb:
                reasons.append(f"swap_used={swap_used_mb:.0f}MB>={max_swap_used_mb:.0f}MB")
            if 0.0 < mem_available_mb < min_mem_available_mb:
                reasons.append(f"mem_avail={mem_available_mb:.0f}MB<{min_mem_available_mb:.0f}MB")

        return GuestHealthStatus(
            healthy=not reasons,
            uptime_s=round(uptime_s, 1),
            load_1m=round(load_1m, 2),
            load_5m=round(load_5m, 2),
            mem_available_mb=mem_available_mb,
            swap_used_mb=swap_used_mb,
            reason=", ".join(reasons),
        )

    def attempt_recovery(
        self,
        ctrl: DeviceController,
        *,
        serial: str = "emulator-5554",
        poll_delay_s: float | None = None,
        force_emulator_restart: bool = False,
    ) -> RecoveryResult:
        """Attempt bounded ADB restart then emulator cold boot within rolling hourly cap.

        Pass ``force_emulator_restart=True`` when the guest Android OS is wedged
        (e.g., ANR storm or 299% sys-CPU thrash) so Step 1 (ADB-only reconnect) is
        bypassed and the emulator cold-reboots immediately.
        """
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

        # Step 1: Lightweight ADB scheduled-task restart + reconnect (skipped when guest OS itself is wedged).
        adb_rc = 0
        err_step1 = ""
        if not force_emulator_restart:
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

        # Physical phones/tablets must never fall through to Step 2: start_emulator.ps1
        # would cold-boot emulator-5554 while the real device stays wedged.
        if not _EMULATOR_SERIAL_RE.fullmatch(serial.strip()):
            return self._recover_physical_device(
                ctrl,
                serial.strip(),
                attempts,
                err_step1,
                force_app_restart=force_emulator_restart,
            )

        # Step 2: Cold-restart emulator via scripts/start_emulator.ps1 + reconnect + relaunch.
        emu_rc, emu_out = self._exec(self._build_emulator_restart_cmd(serial))
        if emu_rc != 0:
            step1_note = (
                "forced_cold_restart"
                if force_emulator_restart
                else (err_step1 or f"adb_rc={adb_rc}")
            )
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
